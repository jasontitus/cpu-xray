"""High-level closed-loop optimization autopilot (`hunt`, `iterate`, `status`).

Turns a single workload command (for example ``./zstd -19 x.txt -o x.txt.zstd``)
into a durable, fail-closed optimization session for an LLM agent or engineer:

  1. ``hunt`` checks for local dynamic-library aliasing, freezes the unmodified
     baseline binary (+ matching ``.dSYM``), runs baseline dry-run on the frozen
     binary to capture exit/stdout/created-file SHA-256 oracles + PMU counters
     (rejecting input-consuming or pre-existing overwritten outputs), profiles
     live hotspots, auto-detects the local repo/build command, extracts the #1
     non-system Amdahl hotspot with forensics, and writes ``turn1_brief.md``.
  2. After editing the hot function, ``iterate`` acquires a session lock,
     captures the full diff vs initial HEAD, rebuilds, rejects silent no-op
     rebuilds, verifies exact output parity + optional ``--verify`` command,
     runs A/A-controlled palindromic hardware ABBA against the current incumbent
     (or original baseline), gates acceptance on ``accepts_optimization`` +
     controlled paired Student-t bounds and advisory bootstrap ``uncertainty_supports_gain``, logs durable history,
     and emits ``turn2_brief.md``.
  3. ``status`` summarizes all iterations, accepted speedups, and best milestones.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any

from .bottleneck import host_has_avx, measure_bottleneck, recorded_compiler, render_bottleneck
from .cost_model import (
    evaluate_cpu_cost,
    render_compact_turn2_digest,
    render_turn1_guardrails,
)
from .hotspot import (
    HotspotEntry,
    discover_hotspots_live,
    extract_optimization_chunk,
    short_symbol_leaf,
)
from .ir_asm_analyzer import analyze_source_function
from .pr_dossier import shorten_middle
from .profiler import (
    ABBAResult,
    CPU_TIME_TIER_MIN_ROUNDS,
    describe_cpu_time_evidence,
    describe_cpu_time_gate,
    _exec_runner,
    accepts_optimization,
    cpu_time_nonregression_gate,
    cpu_time_tier_gate,
    exec_with_counters,
    normalize_cpu_list,
    query_host_status,
    run_abba_comparison,
    safe_unlink_regular,
    uncertainty_supports_gain,
)
from .file_access import check_file_access, describe_findings
from .tolerance import compare_stdout, normalize_tolerance

SESSION_VERSION = 3
# Version 1 sessions predate stdin, batching and evidence tiers; they load with
# stdin=None, batch=1 and hardware-only acceptance.
SUPPORTED_SESSION_VERSIONS = (1, 2, 3)
EVIDENCE_TIERS = ("hardware", "cpu-time")
SHORT_WORKLOAD_MS = 80.0
BATCH_TARGET_MS = 300.0
FALLBACK_MAX_NATIVE_MS = 4000.0
_GCC_CLONE_SUFFIX = re.compile(r"(\.(?:constprop|isra|part|cold|lto_priv|localalias|llvm)(?:\.\d+)?)+$")
FROZEN_STDIN_NAME = "stdin.bin"
RUNNER_LAUNCH_MS = 2.0
WAITING_MIN_OFF_CPU_MS = 5.0
SIMULATE_MODES = ("auto", "always", "never")
SIMULATE_AUTO_MAX_NATIVE_MS = 2000.0
SIMULATION_TOP_DELTAS = 8
MAX_BOTTLENECK_WALL_MS = 20_000.0
_IMPLICIT_OUT_SUFFIXES = (".zst", ".zstd", ".gz", ".lz4", ".bz2", ".xz")
_SYSTEM_SOURCE_PREFIXES = ("/usr/", "/Library/", "/System/", "/Applications/")
_SYSTEM_LIB_PREFIXES = ("/usr/lib/", "/System/Library/", "/lib/", "/lib64/")
_REPO_MARKERS = (
    ".git",
    "Cargo.toml",
    "Makefile",
    "makefile",
    "CMakeLists.txt",
    "build.zig",
    "pyproject.toml",
)
_SYSTEM_BINARY_PATTERNS = (
    "dyld",
    "libsystem_",
    "libdyld",
    "libc++",
    "libc.",
    "libpthread",
    "libm.",
    "ld-linux",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_MAX_TOLERANCE_STDOUT_BYTES = 64 * 1024 * 1024


def _read_stdout_for_tolerance(path: Path) -> bytes:
    size = path.stat().st_size
    if size > _MAX_TOLERANCE_STDOUT_BYTES:
        raise ValueError(
            f"stdout is {size} bytes, above the {_MAX_TOLERANCE_STDOUT_BYTES}-byte "
            "typed-tolerance limit; use --verify + --allow-different-output for very large outputs"
        )
    return path.read_bytes()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    _write_bytes_atomic(path, text.encode("utf-8"))


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _copy_file_atomic(src: Path, dst: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=dst.name + ".", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _run_shell_cmd(
    cmd: str, timeout_s: float, *, cwd: Path, extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    if not cmd or not cmd.strip():
        raise ValueError("command string must be non-empty")
    sh = shutil.which("sh") or "/bin/sh"
    env = {**os.environ, **extra_env} if extra_env else None
    return _exec_runner([sh, "-c", cmd], timeout_s, cwd=cwd, env=env)


def _parse_source_location(loc: str | None) -> tuple[str | None, int | None]:
    if not loc:
        return None, None
    raw = loc.strip()
    if ":" in raw:
        file_part, line_part = raw.rsplit(":", 1)
        if line_part.isdigit():
            return file_part.strip() or None, int(line_part)
    return raw or None, None


def _hotspot_name(entry: HotspotEntry) -> str:
    return entry.demangled or entry.bare_name or entry.symbol


def _is_actionable_hotspot(entry: HotspotEntry) -> bool:
    name = _hotspot_name(entry).strip()
    binary = (entry.binary or "").strip()
    if (
        not name
        or name in ("?", "???")
        or (name.startswith("<") and name.endswith(">"))
        or re.fullmatch(r"0x[0-9a-fA-F]+", name)
    ):
        return False
    if binary in ("", "?") or binary.startswith("["):
        return False
    low_bin = Path(binary).name.lower()
    if any(low_bin.startswith(pref) for pref in _SYSTEM_BINARY_PATTERNS):
        return False
    if any(binary.startswith(pref) for pref in _SYSTEM_SOURCE_PREFIXES):
        return False
    return True


def _resolve_executable(token: str, cwd: Path) -> tuple[Path, str]:
    """Return ``(resolved_real_exe, invoked_basename)`` preserving multicall argv[0] names."""
    if not token or "\x00" in token:
        raise ValueError("workload command executable must be non-empty")
    if "/" in token:
        raw = Path(token)
        invoked_path = raw if raw.is_absolute() else (cwd / raw)
        invoked_name = invoked_path.name
        resolved = invoked_path.resolve(strict=True)
    else:
        found = shutil.which(token)
        if not found:
            raise ValueError(f"executable not found on PATH: {token}")
        invoked_name = Path(token).name
        resolved = Path(found).resolve(strict=True)
    st = resolved.stat()
    if not stat.S_ISREG(st.st_mode) or not os.access(resolved, os.X_OK):
        raise ValueError(f"not an executable regular file: {resolved}")
    return resolved, invoked_name


def _normalize_no_follow(raw: str, cwd: Path) -> Path:
    """Normalize a path relative to resolved ``cwd`` WITHOUT following symlinks on the leaf."""
    p = Path(raw)
    combined = p if p.is_absolute() else (cwd / p)
    return Path(os.path.normpath(str(combined)))


def _assert_not_symlink_path(path: Path, *, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{label} must not be a symlink: {path}")


def _candidate_output_paths(
    argv: list[str], cwd: Path, explicit: list[str] | None,
) -> tuple[list[Path], set[Path], set[Path]]:
    """Collect candidate output paths without following symlinks.

    Returns ``(all_candidates, explicit_user_outputs, flag_designated_outputs)``.
    """
    candidates: list[Path] = []
    explicit_set: set[Path] = set()
    flagged_set: set[Path] = set()
    seen: set[Path] = set()

    def add(raw: str, *, is_explicit: bool = False, is_flagged: bool = False) -> None:
        if not raw or raw == "-" or raw == "/dev/null":
            return
        full = _normalize_no_follow(raw, cwd)
        if str(full) == "/dev/null":
            return
        if is_explicit:
            _assert_not_symlink_path(full, label="--output-file")
            explicit_set.add(full)
        if is_flagged:
            flagged_set.add(full)
        if full not in seen:
            seen.add(full)
            candidates.append(full)

    for item in explicit or []:
        add(item, is_explicit=True)

    exe_name = Path(argv[0]).name.lower() if argv else ""
    args = argv[1:]
    i = 0
    after_ddash = False
    while i < len(args):
        tok = args[i]
        if not after_ddash and tok == "--":
            after_ddash = True
            i += 1
            continue
        if exe_name == "dd" and tok.startswith("of=") and len(tok) > 3:
            add(tok[3:], is_flagged=True)
            i += 1
            continue
        if exe_name == "dd" and tok.startswith("if=") and len(tok) > 3:
            add(tok[3:])
            i += 1
            continue
        if not after_ddash:
            if tok in ("-o", "--output", "--out", "--outfile") and i + 1 < len(args):
                add(args[i + 1], is_flagged=True)
                i += 2
                continue
            if tok.startswith(("--output=", "--out=", "--outfile=")):
                add(tok.split("=", 1)[1], is_flagged=True)
                i += 1
                continue
            if tok.startswith("-o") and len(tok) > 2:
                add(tok[2:], is_flagged=True)
                i += 1
                continue
        if (after_ddash or not tok.startswith("-")) and tok != "-":
            add(tok)
            for suffix in _IMPLICIT_OUT_SUFFIXES:
                add(tok + suffix)
                if tok.endswith(suffix) and len(tok) > len(suffix):
                    add(tok[: -len(suffix)])
        i += 1
    return candidates, explicit_set, flagged_set


def _snapshot_paths(paths: list[Path]) -> dict[Path, tuple[bool, int, int, int, bool]]:
    """Snapshot ``(exists, size, mtime_ns, ino, is_symlink)`` using ``os.lstat``."""
    snap: dict[Path, tuple[bool, int, int, int, bool]] = {}
    for p in paths:
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            snap[p] = (False, 0, 0, 0, False)
            continue
        is_lnk = stat.S_ISLNK(st.st_mode)
        is_reg = stat.S_ISREG(st.st_mode)
        snap[p] = (is_reg or is_lnk, st.st_size if is_reg else 0, st.st_mtime_ns, st.st_ino, is_lnk)
    return snap


def _clean_files(paths: list[Path]) -> None:
    for p in paths:
        safe_unlink_regular(p)


_MAX_PROTECTED_INPUT_COPY_BYTES = 256 * 1024 * 1024
_INPUT_PROTECTION_LIMITATION = (
    "Static argv path inspection only covers positional file arguments and standard -o/--output flags; "
    "pre-existing regular inputs up to 256 MiB are copied in full (larger inputs use a same-directory hardlink "
    "backup that recovers unlinks/renames, not in-place byte overwrites), and files discovered indirectly via "
    "config files, environment variables, directory traversal, or hardcoded paths are not backed up. "
    "Use disposable copies and keep-original flags (-k / -o) for arbitrary commands."
)
_DEFAULT_DELETE_COMPRESSORS = frozenset({
    "gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "lzma", "unlzma", "compress", "uncompress",
})
_COMPRESSOR_OPT_WITH_ARG_LONG = frozenset({
    "--suffix", "--format", "--check", "--memlimit", "--memlimit-compress",
    "--memlimit-decompress", "--memlimit-mt-decompress", "--memory",
    "--threads", "--block-size", "--block-list",
})
_COMPRESSOR_OPT_WITH_ARG_SHORT = frozenset({"S", "F", "C", "M", "T", "b"})
_EXPLICIT_RM_COMPRESSORS = frozenset({"zstd", "unzstd", "lz4", "unlz4", "brotli"})
_ALWAYS_DESTRUCTIVE_BINS = frozenset({"rm", "unlink", "shred", "truncate", "mv"})
_SHELL_BINS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "csh", "tcsh"})


def _short_cluster_has_flag(
    args: list[str],
    target_flags: set[str],
    opts_with_arg: set[str],
    opts_attached_only: set[str] | None = None,
) -> str | None:
    """Scan pre-`--` short option clusters, stopping at option-value characters (`-Ilib`, `-es/a/b/`)."""
    attached_only = opts_attached_only or set()
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        if len(tok) >= 2 and tok[0] == "-" and tok[1] != "-":
            j = 1
            consumed_next = False
            while j < len(tok):
                ch = tok[j]
                if ch in target_flags:
                    return tok
                if ch in opts_with_arg:
                    if j == len(tok) - 1:
                        i += 2
                        consumed_next = True
                    break
                if ch in attached_only:
                    break
                j += 1
            if consumed_next:
                continue
        i += 1
    return None


def _reject_known_destructive_argv(
    argv: list[str], *, context: str = "workload", cwd: Path | None = None
) -> None:
    """Reject well-known destructive CLI invocations before launching the process."""
    if not argv:
        return
    exe_name = Path(argv[0]).name.lower()
    args = argv[1:]
    flags: list[str] = []
    positionals: list[str] = []
    after_ddash = False
    for tok in args:
        if after_ddash:
            positionals.append(tok)
        elif tok == "--":
            after_ddash = True
        elif tok.startswith("-") and tok != "-":
            flags.append(tok)
        else:
            positionals.append(tok)

    if exe_name in _ALWAYS_DESTRUCTIVE_BINS:
        raise ValueError(
            f"{context}: refusing known destructive command `{exe_name}` before launch. "
            "Wrap disposable scratch copies instead of mutating live inputs."
        )
    if exe_name == "find":
        idx = 0
        while idx < len(args):
            tok = args[idx]
            if tok == "-delete":
                raise ValueError(
                    f"{context}: refusing destructive `find ... -delete` before launch."
                )
            if tok in {"-exec", "-execdir", "-ok", "-okdir"} and idx + 1 < len(args):
                end_idx = idx + 1
                while end_idx < len(args):
                    if args[end_idx] == ";":
                        break
                    if args[end_idx] == "+" and end_idx > idx + 1 and args[end_idx - 1] == "{}":
                        break
                    end_idx += 1
                sub_argv = list(args[idx + 1 : end_idx])
                while sub_argv and Path(sub_argv[0]).name.lower() == "env":
                    sub_argv.pop(0)
                    while sub_argv:
                        et = sub_argv[0]
                        if et == "--":
                            sub_argv.pop(0)
                            break
                        if et in {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"} and len(sub_argv) >= 2:
                            sub_argv = sub_argv[2:]
                        elif et.startswith("-") or ("=" in et and not et.startswith("=")):
                            sub_argv.pop(0)
                        else:
                            break
                if sub_argv:
                    sub_exe = Path(sub_argv[0]).name.lower()
                    if sub_exe in (_SHELL_BINS | {"dd"}):
                        raise ValueError(
                            f"{context}: refusing potentially destructive `find {tok} {sub_argv[0]}` before launch."
                        )
                    _reject_known_destructive_argv(
                        sub_argv, context=f"{context} (`find {tok}`)", cwd=cwd
                    )
                idx = end_idx + 1
                continue
            idx += 1
    if exe_name == "dd":
        base_cwd = cwd if cwd is not None else Path.cwd()
        for tok in args:
            if tok.startswith("conv="):
                convs = {c.strip().lower() for c in tok[5:].split(",") if c.strip()}
                if "notrunc" in convs:
                    raise ValueError(
                        f"{context}: refusing in-place `dd {tok}` before launch."
                    )
            if tok.startswith("of=") and len(tok) > 3:
                raw_of = tok[3:]
                if raw_of not in {"-", "/dev/null", "/dev/stdout", "/dev/stderr"}:
                    of_path = _normalize_no_follow(raw_of, base_cwd)
                    if str(of_path) not in {"/dev/null", "/dev/stdout", "/dev/stderr"} and os.path.lexists(of_path):
                        raise ValueError(
                            f"{context}: refusing `dd of={raw_of}` targeting pre-existing path `{of_path}` before launch."
                        )
    if any(f == "--remove-files" for f in flags):
        raise ValueError(
            f"{context}: refusing destructive `--remove-files` flag before launch."
        )
    if exe_name in {"sed", "gsed"}:
        bad_sed = next((f for f in flags if f == "--in-place" or f.startswith("--in-place=")), None)
        if bad_sed is None:
            bad_sed = _short_cluster_has_flag(args, {"i"}, {"e", "f", "l"})
        if bad_sed is not None:
            raise ValueError(
                f"{context}: refusing in-place `{exe_name} {bad_sed}` before launch; write to stdout or a separate output file."
            )
    if exe_name == "perl":
        bad_perl = _short_cluster_has_flag(
            args, {"i"}, {"e", "E", "I", "F"}, {"M", "m", "x", "C", "D", "d", "V"}
        )
        if bad_perl is not None:
            raise ValueError(
                f"{context}: refusing in-place `{exe_name} {bad_perl}` before launch; write to stdout or a separate output file."
            )
    if exe_name == "ruby":
        bad_ruby = _short_cluster_has_flag(
            args, {"i"}, {"e", "I", "r", "C", "E"}, {"F", "K", "x", "W"}
        )
        if bad_ruby is not None:
            raise ValueError(
                f"{context}: refusing in-place `{exe_name} {bad_ruby}` before launch; write to stdout or a separate output file."
            )
    if exe_name in _EXPLICIT_RM_COMPRESSORS:
        bad_brotli_j = _short_cluster_has_flag(args, {"j"}, {"o", "S", "q", "w"}) if exe_name == "brotli" else None
        if "--rm" in flags or bad_brotli_j is not None:
            raise ValueError(
                f"{context}: refusing destructive `--rm`/`-j` mode on `{exe_name}` before launch; "
                "use `-k` or `-o <out>` for repeatable benchmarking."
            )
    if exe_name in _DEFAULT_DELETE_COMPRESSORS:
        safe_long = {"--keep", "--stdout", "--to-stdout", "--test", "--list", "--help", "--version"}
        comp_has_safe = False
        comp_has_files_list = False
        comp_positionals: list[str] = []
        i = 0
        comp_after_ddash = False
        while i < len(args):
            tok = args[i]
            if comp_after_ddash:
                comp_positionals.append(tok)
                i += 1
                continue
            if tok == "--":
                comp_after_ddash = True
                i += 1
                continue
            if tok == "-" or not tok.startswith("-"):
                comp_positionals.append(tok)
                i += 1
                continue
            if tok.startswith("--"):
                if tok in {"--files", "--files0"} or tok.startswith(("--files=", "--files0=")):
                    comp_has_files_list = True
                    i += 1
                    continue
                if "=" in tok:
                    if tok.split("=", 1)[0] in safe_long:
                        comp_has_safe = True
                    i += 1
                    continue
                if tok in safe_long:
                    comp_has_safe = True
                    i += 1
                    continue
                if tok in _COMPRESSOR_OPT_WITH_ARG_LONG:
                    i += 2
                    continue
                i += 1
                continue
            j = 1
            consumed_next = False
            while j < len(tok):
                ch = tok[j]
                if ch in "kctlhV":
                    comp_has_safe = True
                    j += 1
                elif ch in _COMPRESSOR_OPT_WITH_ARG_SHORT:
                    if j == len(tok) - 1:
                        i += 2
                        consumed_next = True
                    break
                else:
                    j += 1
            if not consumed_next:
                i += 1
        if (comp_has_files_list or any(p != "-" for p in comp_positionals)) and not comp_has_safe:
            raise ValueError(
                f"{context}: refusing known destructive command `{exe_name}` without `-k`/`--keep` or `-c`/`--stdout` "
                "before launch; pass `-k` or `-c` so input files are preserved."
            )


class _ProtectedInputs:
    """Stage pre-existing regular input files before a baseline dry-run and restore them on deletion/mutation."""

    def __init__(self, candidates: list[Path], explicit_outputs: set[Path]) -> None:
        self._candidates = candidates
        self._explicit = explicit_outputs
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._sibling_links: list[Path] = []
        self._backups: dict[Path, tuple[Path, int, int, int, int, str | None]] = {}

    def __enter__(self) -> _ProtectedInputs:
        to_protect: list[tuple[Path, os.stat_result]] = []
        for p in self._candidates:
            if p in self._explicit:
                continue
            try:
                st = os.lstat(p)
            except FileNotFoundError:
                continue
            if not stat.S_ISLNK(st.st_mode) and stat.S_ISREG(st.st_mode):
                to_protect.append((p, st))
        if not to_protect:
            return self
        self._temp_dir = tempfile.TemporaryDirectory(prefix="cpu-xray-input-guard-")
        stage_root = Path(self._temp_dir.name)
        for idx, (p, st) in enumerate(to_protect):
            bpath = stage_root / f"in_{idx}.bak"
            digest: str | None = None
            if st.st_size <= _MAX_PROTECTED_INPUT_COPY_BYTES:
                shutil.copy2(p, bpath)
                digest = _sha256(bpath)
            else:
                linked = False
                try:
                    os.link(p, bpath)
                    linked = True
                except OSError:
                    sib = p.parent / f".cpu-xray-guard-{os.getpid()}-{idx}.bak"
                    try:
                        os.link(p, sib)
                        bpath = sib
                        self._sibling_links.append(sib)
                        linked = True
                    except OSError:
                        linked = False
                if not linked:
                    continue
            self._backups[p] = (bpath, st.st_size, st.st_mtime_ns, st.st_atime_ns, st.st_mode, digest)
        return self

    def changed_content(self, path: Path) -> bool:
        rec = self._backups.get(path)
        if rec is None:
            return False
        _, exp_size, _, _, exp_mode, exp_sha = rec
        try:
            st = os.lstat(path)
        except OSError:
            return True
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return True
        if stat.S_IMODE(st.st_mode) != stat.S_IMODE(exp_mode) or st.st_size != exp_size:
            return True
        if exp_sha is not None:
            try:
                return _sha256(path) != exp_sha
            except OSError:
                return True
        return False

    def restore_all(self) -> list[Path]:
        restored: list[Path] = []
        for p, (bpath, exp_size, mtime_ns, atime_ns, mode, exp_sha) in self._backups.items():
            try:
                needs_restore = False
                try:
                    st = os.lstat(p)
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                        needs_restore = True
                    elif (
                        st.st_size != exp_size
                        or st.st_mtime_ns != mtime_ns
                        or stat.S_IMODE(st.st_mode) != stat.S_IMODE(mode)
                    ):
                        needs_restore = True
                    elif exp_sha is not None and _sha256(p) != exp_sha:
                        needs_restore = True
                except OSError:
                    needs_restore = True
                if not needs_restore or not os.path.lexists(bpath):
                    continue
                try:
                    st_bak = os.lstat(bpath)
                    if stat.S_ISREG(st_bak.st_mode):
                        os.chmod(bpath, stat.S_IMODE(mode) | 0o400)
                except OSError:
                    pass
                if not bpath.is_file():
                    continue
                if os.path.lexists(p):
                    try:
                        st_cur = os.lstat(p)
                        if stat.S_ISLNK(st_cur.st_mode):
                            p.unlink()
                        elif stat.S_ISDIR(st_cur.st_mode):
                            try:
                                os.chmod(p, 0o700)
                            except OSError:
                                pass
                            for w_root, w_dirs, w_files in os.walk(p, topdown=True, followlinks=False):
                                w_rp = Path(w_root)
                                for d_name in w_dirs:
                                    dp = w_rp / d_name
                                    try:
                                        if not stat.S_ISLNK(os.lstat(dp).st_mode):
                                            os.chmod(dp, 0o700)
                                    except OSError:
                                        pass
                                for f_name in w_files:
                                    fp = w_rp / f_name
                                    try:
                                        if not stat.S_ISLNK(os.lstat(fp).st_mode):
                                            os.chmod(fp, 0o600)
                                    except OSError:
                                        pass
                            shutil.rmtree(p)
                        elif not stat.S_ISREG(st_cur.st_mode):
                            p.unlink()
                    except OSError:
                        pass
                _copy_file_atomic(bpath, p)
                try:
                    os.chmod(p, stat.S_IMODE(mode))
                    os.utime(p, ns=(atime_ns, mtime_ns))
                except OSError:
                    pass
                restored.append(p)
            except OSError:
                continue
        return restored

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is not None:
                try:
                    self.restore_all()
                except OSError:
                    pass
        finally:
            for sib in self._sibling_links:
                try:
                    sib.unlink(missing_ok=True)
                except OSError:
                    pass
            self._sibling_links.clear()
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None


def _check_local_dynamic_deps(exe_path: Path, repo: Path | None) -> list[str]:
    """Detect in-repo or relative-loader shared libraries that break frozen-baseline isolation."""
    hazards: list[str] = []
    sys_name = platform.system()
    roots = [exe_path.parent.resolve()]
    if repo is not None:
        roots.append(repo.resolve())

    def _is_under_roots(dep_path: Path) -> bool:
        try:
            res = dep_path.resolve()
        except OSError:
            return False
        for r in roots:
            if res == r or r in res.parents:
                return True
        return False

    if sys_name == "Darwin":
        otool = shutil.which("otool")
        if not otool:
            return hazards
        try:
            proc = _exec_runner([otool, "-L", str(exe_path)], 15)
        except (OSError, subprocess.SubprocessError):
            return hazards
        if proc.returncode != 0:
            return hazards
        for line in proc.stdout.splitlines()[1:]:
            dep = line.strip().split(" (", 1)[0].strip()
            if not dep or dep == str(exe_path) or any(dep.startswith(p) for p in _SYSTEM_LIB_PREFIXES):
                continue
            if dep.startswith(("@rpath/", "@loader_path/", "@executable_path/")):
                hazards.append(dep)
            elif dep.startswith("/") and _is_under_roots(Path(dep)):
                hazards.append(dep)
    elif sys_name == "Linux":
        ldd = shutil.which("ldd")
        if ldd:
            try:
                proc = _exec_runner([ldd, str(exe_path)], 15)
            except (OSError, subprocess.SubprocessError):
                proc = None
            if proc and proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "=>" in line:
                        rhs = line.split("=>", 1)[1].strip().split(" (", 1)[0].strip()
                        if rhs.startswith("/") and _is_under_roots(Path(rhs)):
                            hazards.append(rhs)
        readelf = shutil.which("readelf")
        if readelf:
            try:
                proc = _exec_runner([readelf, "-d", str(exe_path)], 15)
            except (OSError, subprocess.SubprocessError):
                proc = None
            if proc and proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "(RPATH)" in line or "(RUNPATH)" in line:
                        if "$ORIGIN" in line:
                            hazards.append(line.strip())
                        for r in roots:
                            if str(r) in line:
                                hazards.append(line.strip())
    return sorted(set(hazards))


def _find_repo_root(search_starts: list[Path]) -> Path | None:
    """Prefer enclosing ``.git`` root over nested sub-Makefiles/sub-crates."""
    git = shutil.which("git")
    for start in search_starts:
        if any(str(start).startswith(pref) for pref in _SYSTEM_SOURCE_PREFIXES):
            continue
        if git and start.is_dir():
            try:
                proc = _exec_runner([git, "rev-parse", "--show-toplevel"], 10, cwd=start)
                if proc.returncode == 0 and proc.stdout.strip():
                    top = Path(proc.stdout.strip()).resolve()
                    if top.is_dir() and str(top) not in ("/tmp", "/private/tmp"):
                        return top
            except (OSError, subprocess.SubprocessError):
                pass
        for cur in (start, *start.parents):
            if cur == cur.parent or str(cur) in ("/opt/homebrew", "/usr/local", "/tmp", "/private/tmp"):
                break
            if (cur / ".git").exists():
                return cur.resolve()

    for start in search_starts:
        if any(str(start).startswith(pref) for pref in _SYSTEM_SOURCE_PREFIXES):
            continue
        for cur in (start, *start.parents):
            if cur == cur.parent or str(cur) in ("/opt/homebrew", "/usr/local", "/tmp", "/private/tmp"):
                break
            if any((cur / m).exists() for m in _REPO_MARKERS):
                return cur.resolve()
    return None


def _infer_build_cmd(repo: Path, exe_path: Path) -> tuple[str | None, str]:
    exe_name = exe_path.name
    if (repo / "Cargo.toml").is_file():
        profile_flag = "--release"
        try:
            rel = exe_path.relative_to(repo)
            parts = rel.parts
            if len(parts) >= 3 and parts[0] == "target":
                if parts[1] == "debug":
                    profile_flag = ""
                elif parts[1] != "release":
                    profile_flag = f"--profile {shlex.quote(parts[1])}"
        except ValueError:
            pass
        cmd = f"cargo build {profile_flag} --bin {shlex.quote(exe_name)}".replace("  ", " ").strip()
        return cmd, "auto_detected"

    if (repo / "build.zig").is_file():
        pinned_zig = repo / ".zig-toolchain" / "zig"
        zig_bin = "./.zig-toolchain/zig" if (pinned_zig.is_file() and os.access(pinned_zig, os.X_OK)) else "zig"
        strip_flag = ""
        try:
            bzig = (repo / "build.zig").read_text(encoding="utf-8", errors="ignore")
            bzig_nc = re.sub(r"//[^\n]*", "", bzig)
            if re.search(r'\.\s*option\s*\(\s*bool\s*,\s*"strip"\s*,', bzig_nc):
                strip_flag = " -Dstrip=false"
        except OSError:
            pass
        return f"{zig_bin} build -Doptimize=ReleaseFast{strip_flag}", "auto_detected"

    # Walk upward from exe_path.parent up to repo looking for CMakeCache.txt.
    for cur in (exe_path.parent, *exe_path.parent.parents):
        if (cur / "CMakeCache.txt").is_file():
            try:
                rel_build = cur.relative_to(repo)
                return f"cmake --build {shlex.quote(str(rel_build))} -j", "auto_detected"
            except ValueError:
                return f"cmake --build {shlex.quote(str(cur))} -j", "auto_detected"
        if cur == repo or cur == cur.parent:
            break
    if (repo / "CMakeLists.txt").is_file() and (repo / "build" / "CMakeCache.txt").is_file():
        return "cmake --build build -j", "auto_detected"

    # Check Makefile in exe_path.parent first (e.g. zstd/programs/Makefile) then repo root.
    mk_dirs: list[Path] = []
    try:
        rel_dir = exe_path.parent.relative_to(repo)
        if str(rel_dir) != ".":
            mk_dirs.append(exe_path.parent)
    except ValueError:
        pass
    mk_dirs.append(repo)

    for d in mk_dirs:
        for mk_name in ("Makefile", "makefile"):
            mk = d / mk_name
            if not mk.is_file():
                continue
            try:
                text = mk.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            c_flag = ""
            if d != repo:
                c_flag = f"-C {shlex.quote(str(d.relative_to(repo)))} "
            if re.search(rf"^{re.escape(exe_name)}\s*:", text, re.M):
                return f"make {c_flag}-j {shlex.quote(exe_name)}", "auto_detected"
            return f"make {c_flag}-j", "auto_detected"
    return None, "none"


def _detect_repo_and_build(
    exe_path: Path,
    hotspots: list[HotspotEntry],
    explicit_repo: str | Path | None,
    explicit_build: str | None,
    site_paths: list[Path] | None = None,
) -> tuple[Path | None, str | None, str]:
    """Locate the local source repository and infer a build command when possible."""
    if explicit_repo is not None:
        repo: Path | None = Path(explicit_repo).resolve(strict=True)
        if not repo.is_dir():
            raise ValueError(f"--repo is not a directory: {explicit_repo}")
    else:
        search_starts: list[Path] = []
        for sp in site_paths or []:
            if sp.exists() and not any(str(sp).startswith(pref) for pref in _SYSTEM_SOURCE_PREFIXES):
                search_starts.append(sp.parent)
        for h in hotspots[:8]:
            sf, _ = _parse_source_location(h.source_location)
            if not sf or any(sf.startswith(pref) for pref in _SYSTEM_SOURCE_PREFIXES):
                continue
            p = Path(sf)
            if p.is_absolute() and p.exists():
                search_starts.append(p.parent)
        search_starts.append(exe_path.parent)
        repo = _find_repo_root(search_starts)

    if explicit_build is not None:
        return repo, explicit_build, "explicit"
    if repo is None:
        return None, None, "none"
    cmd, source = _infer_build_cmd(repo, exe_path)
    return repo, cmd, source


def _git_info(repo: Path | None) -> tuple[bool, Path | None, bool, str | None, list[str]]:
    """Return ``(is_git_repo, git_root, tracked_clean, head_sha, initial_untracked)``."""
    if repo is None:
        return False, None, False, None, []
    git = shutil.which("git")
    if not git:
        return False, None, False, None, []
    try:
        top = _exec_runner([git, "rev-parse", "--show-toplevel"], 15, cwd=repo)
        if top.returncode != 0 or not top.stdout.strip():
            return False, None, False, None, []
        git_root = Path(top.stdout.strip()).resolve()
        st = _exec_runner([git, "status", "--porcelain", "--untracked-files=no"], 15, cwd=git_root)
        hd = _exec_runner([git, "rev-parse", "HEAD"], 15, cwd=git_root)
        ut = _exec_runner([git, "ls-files", "--others", "--exclude-standard", "-z"], 15, cwd=git_root)
    except (OSError, subprocess.SubprocessError):
        return False, None, False, None, []
    if st.returncode != 0:
        return False, None, False, None, []
    tracked_clean = st.stdout.strip() == ""
    head = hd.stdout.strip() if hd.returncode == 0 else None
    untracked = [p for p in ut.stdout.split("\0") if p] if ut.returncode == 0 else []
    return True, git_root, tracked_clean, head, untracked


def _git_head_sha(git_root: Path | None) -> str | None:
    if git_root is None:
        return None
    git = shutil.which("git")
    if not git:
        return None
    try:
        hd = _exec_runner([git, "rev-parse", "HEAD"], 15, cwd=git_root)
    except (OSError, subprocess.SubprocessError):
        return None
    return hd.stdout.strip() if hd.returncode == 0 and hd.stdout.strip() else None


def _capture_git_tracked_state(git_root: Path | None) -> dict[str, str] | None:
    """Snapshot HEAD, staged diff, unstaged diff, and tracked status so rollback never discards concurrent edits."""
    if git_root is None:
        return None
    git = shutil.which("git")
    if not git:
        return None
    try:
        hd = _exec_runner([git, "--no-optional-locks", "rev-parse", "HEAD"], 15, cwd=git_root)
        st = _exec_runner([git, "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"], 15, cwd=git_root)
        staged = _exec_runner([git, "--no-optional-locks", "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "--cached", "HEAD"], 15, cwd=git_root, text=False)
        unstaged = _exec_runner([git, "--no-optional-locks", "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color"], 15, cwd=git_root, text=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if any(p.returncode != 0 for p in (hd, st, staged, unstaged)):
        return None
    return {
        "head": hd.stdout.strip(),
        "status_sha256": _sha256_text(st.stdout),
        "staged_sha256": hashlib.sha256(staged.stdout).hexdigest(),
        "unstaged_sha256": hashlib.sha256(unstaged.stdout).hexdigest(),
    }


def _run_verify_oracle(
    verify_cmd: str,
    *,
    timeout_s: float,
    cwd: Path,
    cand_stdout: Path,
    case_kind: str,
    case_index: int,
    case_args: str,
    output_files: list[Path] | None = None,
    base_stdout: Path | None = None,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Execute `--verify` before outputs are cleaned, providing uniform case metadata in the environment."""
    out_list = [str(p) for p in (output_files or [])]
    extra_env = {
        "CPU_XRAY_CANDIDATE_STDOUT": str(cand_stdout),
        "CPU_XRAY_BASELINE_STDOUT": str(base_stdout) if (base_stdout is not None and base_stdout.is_file()) else "",
        "CPU_XRAY_CASE_KIND": case_kind,
        "CPU_XRAY_CASE_INDEX": str(case_index),
        "CPU_XRAY_CASE_ARGS": case_args,
        "CPU_XRAY_OUTPUT_FILES": os.pathsep.join(out_list),
        "CPU_XRAY_OUTPUT_FILES_JSON": json.dumps(out_list),
    }
    t0 = time.monotonic()
    try:
        proc = _run_shell_cmd(verify_cmd, timeout_s, cwd=cwd, extra_env=extra_env)
    except subprocess.TimeoutExpired:
        elapsed = round((time.monotonic() - t0) * 1000.0, 1)
        rec = {
            "kind": case_kind, "index": case_index, "args": case_args, "output_files": out_list,
            "verified": True, "passed": False, "exit_code": 124, "timed_out": True, "wall_ms": elapsed,
        }
        return False, f"--verify timed out: {verify_cmd}", rec
    except OSError as exc:
        elapsed = round((time.monotonic() - t0) * 1000.0, 1)
        rec = {
            "kind": case_kind, "index": case_index, "args": case_args, "output_files": out_list,
            "verified": True, "passed": False, "exit_code": 127, "timed_out": False, "wall_ms": elapsed,
        }
        return False, str(exc), rec
    elapsed = round((time.monotonic() - t0) * 1000.0, 1)
    passed = proc.returncode == 0
    detail = "" if passed else ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-400:]
    rec = {
        "kind": case_kind, "index": case_index, "args": case_args, "output_files": out_list,
        "verified": True, "passed": passed, "exit_code": proc.returncode, "timed_out": False, "wall_ms": elapsed,
    }
    if not passed:
        return False, f"--verify failed (exit={proc.returncode}): {detail}", rec
    return True, None, rec


def _git_diff_vs_head(git_root: Path | None) -> tuple[bytes, list[str], list[str]]:
    """A failed snapshot must never be mistaken for an empty diff."""
    if git_root is None:
        return b"", [], []
    git = shutil.which("git")
    if not git:
        raise ValueError("Cannot capture candidate patch: git unavailable")

    def capture(*args: str) -> bytes:
        try:
            proc = _exec_runner([git, "--no-optional-locks", *args], 15, cwd=git_root, text=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Cannot capture candidate patch: {exc}") from exc
        if proc.returncode:
            raise ValueError(f"Cannot capture candidate patch: {os.fsdecode(proc.stderr).strip()}")
        return proc.stdout

    patch = capture("diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv", "HEAD")
    names = capture("diff", "--name-only", "--no-renames", "-z", "HEAD")
    others = capture("ls-files", "--others", "--exclude-standard", "-z")
    if bool(patch) != bool(names):
        raise ValueError("Cannot capture candidate patch: changed paths disagree with diff")
    return patch, os.fsdecode(names).split("\0")[:-1], os.fsdecode(others).split("\0")[:-1]


def _validate_candidate_patch(root: Path, patch: Path, expected_sha: str) -> None:
    if patch.is_symlink() or not patch.is_file() or _sha256(patch) != expected_sha:
        raise ValueError("candidate.patch missing or modified")
    if not patch.stat().st_size:
        raise ValueError("candidate.patch is empty")
    current, _, _ = _git_diff_vs_head(root)
    if hashlib.sha256(current).hexdigest() != expected_sha:
        raise ValueError("tracked working-tree diff changed during iteration")
    check = _exec_runner(["git", "apply", "--check", "--reverse", str(patch)], 30, cwd=root, text=False)
    if check.returncode:
        raise ValueError("candidate.patch failed reverse apply check: " + os.fsdecode(check.stderr).strip()[-200:])


def _read_source_snippet(path: Path, line: int, radius: int = 45) -> str:
    try:
        all_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if not all_lines:
        return ""
    start = max(1, (line or 1) - radius)
    end = min(len(all_lines), (line or 1) + radius)
    return "\n".join(f"{idx:5d}: {all_lines[idx - 1]}" for idx in range(start, end + 1))


def _index_sampled_site_locations(inst_rep: Any) -> tuple[dict[str, tuple[str, int]], list[Path]]:
    """Extract full source file/line mappings from ``SampledCodeReport.sites``."""
    by_fn: dict[str, tuple[str, int]] = {}
    paths: list[Path] = []
    sc = getattr(inst_rep, "sampled_code", None)
    if not sc or not getattr(sc, "available", False):
        return by_fn, paths
    for site in getattr(sc, "sites", []) or []:
        frames = getattr(site, "inline_frames", None) or []
        for fr in frames:
            fpath = getattr(fr, "file", None)
            line = getattr(fr, "line", None) or 0
            fname = getattr(fr, "function", None)
            if not fpath or not fname:
                continue
            p = Path(fpath)
            if p.is_absolute() and p.is_file():
                paths.append(p)
                if fname not in by_fn:
                    by_fn[fname] = (str(p.resolve()), int(line))
    return by_fn, paths


def _resolve_hotspot_file(
    hotspot: HotspotEntry,
    repo: Path | None,
    extra_locs: dict[str, tuple[str, int]] | None = None,
    exe_path: Path | None = None,
) -> tuple[Path | None, int | None]:
    return _locate_hotspot_source(hotspot, repo, extra_locs, exe_path)[:2]


def _locate_hotspot_source(
    hotspot: HotspotEntry,
    repo: Path | None,
    extra_locs: dict[str, tuple[str, int]] | None,
    exe_path: Path | None,
) -> tuple[Path | None, int | None, bool]:
    """The hotspot's source file and line, and whether only the file's name supports the match."""
    # 1. Check full-path mapping from sampled_code sites first (handles xctrace skip==0!).
    if extra_locs:
        for key in (_hotspot_name(hotspot), hotspot.symbol, hotspot.bare_name):
            if key and key in extra_locs:
                fp, ln = extra_locs[key]
                p = Path(fp)
                if p.is_file():
                    return _repo_copy_of(p.resolve(), repo) or p.resolve(), ln or None, False

    # 2. Check HotspotEntry.source_location, by the full path debug info gives where the profiler kept it.
    sf, line = _parse_source_location(hotspot.source_location)
    if sf:
        full = hotspot.source_path or sf
        p = Path(full)
        if p.is_absolute() and p.is_file():
            return _repo_copy_of(p.resolve(), repo) or p.resolve(), line, False
        if p.is_absolute() and _is_dependency_path(p):
            return None, line, False  # a same-named project file is a different file
        if repo is not None:
            cand = repo / full
            if not p.is_absolute() and len(p.parts) > 1 and cand.is_file():
                return cand.resolve(), line, False
            matches = _repo_files_named(repo, p.name)
            if matches:
                # A file name alone proves nothing (every Rust crate has a `lib.rs`): ask the debug info.
                built = _dwarf_source_path(hotspot, exe_path)
                if built is not None and built.name == p.name:
                    return _repo_copy_of(built, repo) or built, line, False
            if not p.is_absolute() and cand.is_file():
                return cand.resolve(), line, True
            closest = _closest_path(matches, p, repo)
            if closest is not None:
                return closest, line, True
    return None, line, False


def _repo_files_named(repo: Path, name: str) -> list[Path]:
    """Skips hidden trees: VCS data and patch backups (quilt's `.pc/`) hold stale copies."""
    return [m for m in repo.rglob(name)
            if m.is_file() and not any(part.startswith(".") for part in m.relative_to(repo).parts[:-1])]


# Directories a package manager or toolchain owns. Cargo's carry a 16-digit hash, wherever CARGO_HOME is.
_DEPENDENCY_PATH = re.compile(
    r"/registry/src/[^/]+-[0-9a-f]{16}/|/git/checkouts/[^/]+-[0-9a-f]{16}/|/rustlib/"
    r"|^/rustc/[^/]+/(?:library|compiler)/|/rustc-[^/]+/library/"
    r"|/node_modules/|/(?:site|dist)-packages/|/pkg/mod/|/usr/include/")


def _is_dependency_path(path: Path) -> bool:
    """A path a package manager or toolchain owns, so it never names a project file."""
    return _DEPENDENCY_PATH.search(path.as_posix()) is not None


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _repo_copy_of(source: Path, repo: Path | None) -> Path | None:
    """The one byte-identical file in the repo, for a binary built from another checkout of it."""
    if repo is None or _inside(source, repo) or _is_dependency_path(source):
        return None
    def content(path: Path) -> bytes | None:
        try:
            return path.read_bytes()
        except OSError:
            return None

    wanted = content(source)
    same = [m for m in _repo_files_named(repo, source.name) if content(m) == wanted] if wanted is not None else []
    return _closest_path(same, source, repo)


def _closest_path(candidates: list[Path], wanted: Path, repo: Path) -> Path | None:
    """The repo file sharing the most trailing path components with `wanted`; None when that is a tie.

    A file whose whole path inside the repo matches wins a tie: `src/lib.rs` over the copy
    `cargo package` leaves in `target/package/demo-0.1.0/src/lib.rs`.
    """
    scores: dict[Path, tuple[int, bool]] = {}
    for path in candidates:
        inside = path.relative_to(repo).parts
        shared = 0
        for ours, theirs in zip(reversed(inside), reversed(wanted.parts)):
            if ours != theirs:
                break
            shared += 1
        # A file and symlinks to it are one candidate.
        scores[path.resolve()] = max(scores.get(path.resolve(), (0, False)), (shared, shared == len(inside)))
    best = [path for path, score in scores.items() if score == max(scores.values())]
    return best[0] if len(best) == 1 else None


def _dwarf_source_path(hotspot: HotspotEntry, exe_path: Path | None = None) -> Path | None:
    """The source file the binary's debug info names for the hotspot's function, if it exists here."""
    binary, symbol = hotspot.binary, hotspot.symbol or hotspot.bare_name
    if exe_path is not None and binary == exe_path.name:
        binary = str(exe_path)  # perf samples carry only the file name
    nm, symbolizer = shutil.which("nm"), shutil.which("llvm-symbolizer")
    if not (binary and symbol and nm and symbolizer and Path(binary).is_file()):
        return None
    try:
        listing = subprocess.run([nm, "--defined-only", binary], capture_output=True, text=True, timeout=30).stdout
        address = next((fields[0] for fields in (line.split() for line in listing.splitlines())
                        if len(fields) == 3 and fields[2] == symbol), None)
        if address is None:
            return None
        out = subprocess.run([symbolizer, f"--obj={binary}", f"0x{address}"], capture_output=True, text=True,
                             timeout=30).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    if len(out) < 2:
        return None
    path = Path(out[1].rsplit(":", 2)[0])
    return path.resolve() if path.is_absolute() and path.is_file() else None


def _find_compile_commands(repo: Path | None, exe_path: Path) -> Path | None:
    search = [exe_path.parent]
    if repo is not None:
        search.extend([repo, repo / "build", repo / "cmake-build-release"])
    for d in search:
        cc = d / "compile_commands.json"
        if cc.is_file():
            return cc.resolve()
    return None


def _source_lang(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".rs":
        return "rust"
    if suf in (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"):
        return "cpp"
    if suf == ".zig":
        return "zig"
    return "c"


def _extract_target_brief(
    hotspots: list[HotspotEntry],
    repo: Path | None,
    exe_path: Path,
    target_function: str | None,
    target_rank: int,
    *,
    invoked_name: str | None = None,
    saved_profile: str | None = None,
    extra_locs: dict[str, tuple[str, int]] | None = None,
    measured: dict[str, float] | None = None,
    compile_commands: Path | None = None,
) -> dict[str, Any]:
    actionable = [h for h in hotspots if _is_actionable_hotspot(h)]
    exe_names = {exe_path.name}
    if invoked_name:
        exe_names.add(invoked_name)
    in_exe = [h for h in actionable if Path(h.binary or "").name in exe_names]
    pool = in_exe or actionable
    if not hotspots:
        return {"available": False, "reason": "No hotspots sampled (workload may be too short or stripped)."}
    chosen: HotspotEntry | None = None
    if target_function:
        for h in hotspots:
            names = (_hotspot_name(h), h.bare_name, h.symbol)
            if any(target_function == n or target_function in n for n in names if n):
                chosen = h
                break
        if chosen is None:
            return {
                "available": False,
                "reason": f"Requested target function {target_function!r} not in sampled hotspots.",
            }
    else:
        if not pool:
            return {
                "available": False,
                "reason": (
                    "Only system/dyld or unsymbolized frames were sampled "
                    "(workload likely finished too quickly or binary is stripped)."
                ),
            }
        if target_rank < 1 or target_rank > len(pool):
            return {
                "available": False,
                "reason": f"Requested --rank {target_rank} exceeds available actionable hotspots ({len(pool)}).",
            }
        chosen = pool[target_rank - 1]
    src_path, src_line, name_only = _locate_hotspot_source(chosen, repo, extra_locs, exe_path)
    fn_name = _hotspot_name(chosen)
    chunk_fn = chosen.bare_name or fn_name
    target: dict[str, Any] = {
        "available": True,
        "function": fn_name,
        "bare_name": chosen.bare_name,
        "exclusive_pct": chosen.exclusive_pct,
        "amdahl_speedup_if_2_0x": chosen.amdahl_speedup_if_2_0x,
        "amdahl_max_ceiling": chosen.amdahl_max_ceiling,
        "source_location": chosen.source_location,
        # Library code charged to this function (called libc/kernel code, or inlined toolchain helpers).
        "library_helpers": list(chosen.inlined_library_helpers or []),
        "source_file": str(src_path) if src_path else _parse_source_location(chosen.source_location)[0],
        "source_line": src_line,
        "chunk_extracted": False,
        "regime": None,
        "turn1_guardrails": "",
        "forensics": "",
        "snippet": "",
        "notes": [],
    }

    # If DWARF didn't supply a file path but we have a local repo, try repo-wide chunk lookup!
    chunk = None
    cc_db = compile_commands or _find_compile_commands(repo, exe_path)
    cc_kwargs: dict[str, Any] = {"compile_commands": str(cc_db)} if cc_db else {}

    # A name search of the repo cannot find a dependency's source, only something that looks like it.
    foreign = bool(chosen.source_path) and _is_dependency_path(Path(chosen.source_path))
    if src_path is None and repo is not None and chunk_fn and not foreign:
        try:
            chunk = extract_optimization_chunk(repo, chunk_fn, cpu="local", **cc_kwargs)
            src_path = Path(chunk.file_path).resolve()
            src_line = chunk.start_line
            target["source_file"] = str(src_path)
            target["source_line"] = src_line
        except Exception:
            pass

    outside_repo = repo is not None and (foreign if src_path is None else not _inside(src_path, repo))
    target["outside_repo"] = outside_repo
    named = src_path or chosen.source_path
    if outside_repo and _is_dependency_path(Path(named)):
        target["notes"].append(
            f"This source is outside the repo (`{named}`), so `iterate` cannot record, promote or "
            "revert an edit to it. Copy the dependency into the repo and build from there"
            + (" (`[patch.crates-io]`)" if _source_lang(Path(named)) == "rust" else "")
            + ", call it less, replace it, or pick another target with `--rank`.")
    elif outside_repo:
        target["notes"].append(
            f"This source is outside the repo (`{named}`), so `iterate` cannot record, promote or revert an edit to it. "
            "If it belongs to another checkout of this project, rebuild from the repo or pass that checkout as `--repo`; "
            "otherwise bring it into the repo or pick another target with `--rank`.")
    elif name_only:
        target["notes"].append(
            f"`{src_path.name}` was matched by its name only"
            + (f" (the binary was built from `{chosen.source_path}`)" if chosen.source_path else "")
            + ": check that it is the file that was compiled.")
    if src_path is None and foreign:
        target["source_file"] = chosen.source_path
        return target
    if src_path is None:
        target["notes"].append(
            "Source file not found locally (binary may be stripped or built elsewhere). "
            "Rebuild from a local checkout with `-O3 -g` / `debug = 2` and pass `--repo <dir>`."
        )
        return target

    lang = _source_lang(src_path)
    forbid_unsafe = False
    ws_kb: float | None = None
    chunk_root = repo if (repo is not None and lang == "rust" and not outside_repo) else src_path
    if chunk is None:
        try:
            selector = f"{src_path}:{src_line}" if src_line else chunk_fn
            chunk = extract_optimization_chunk(chunk_root, selector, cpu="local", **cc_kwargs)
        except Exception as exc:
            target["notes"].append(f"Automatic AST chunk extraction fell back to line snippet: {exc}")
            if cc_db is None and lang in ("c", "cpp") and "file not found" in str(exc):
                target["notes"].append(
                    "No `compile_commands.json` was found, so the project's include paths and defines are unknown. "
                    "Record one from a real build (`bear -- make`, or `cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`) "
                    "in the repo root, then re-run `hunt`.")
            target["snippet"] = _read_source_snippet(src_path, src_line or 1)

    if chunk is not None:
        target["chunk_extracted"] = True
        target["chunk_file"] = chunk.file_path
        target["chunk_lines"] = [chunk.start_line, chunk.end_line]
        target["snippet"] = chunk.assembled_prompt_chunk
        forbid_unsafe = chunk.forbid_unsafe
        profiled = str(target.get("function") or "")
        if chunk.target_function and profiled and not re.search(
                rf"(?<![\w]){re.escape(chunk.target_function)}(?![\w])", profiled):
            # The profiler charges inlined code to its caller; the hot source line lives in another function.
            target["source_function"] = chunk.target_function
            where = f"`{src_path.name}:{src_line}`" if src_line else f"`{src_path.name}`"
            target["notes"].append(
                f"The hot line {where} is inside `{chunk.target_function}`, which the compiler inlined into "
                f"`{profiled}`; the source shown is `{chunk.target_function}`. Edit it there.")
        chunk_fn = chunk.target_function
        if chunk.table_footprints:
            ws_kb = sum(chunk.table_footprints.values()) / 1024.0

    try:
        if lang != "zig":
            target["turn1_guardrails"] = render_turn1_guardrails(
                "local", lang=lang, forbid_unsafe=forbid_unsafe, working_set_kb=ws_kb,
                enable_specializations=False,
            )
    except Exception as exc:
        target["notes"].append(f"CPU guardrails unavailable: {exc}")

    # Avoidable work shows in the source, whether or not the release code was sampled too.
    rerun = "" if saved_profile else "; re-run `hunt --instructions` for release-binary ASM/MCA forensics"
    if lang != "zig":
        try:
            analyze_target = chunk_root if lang == "rust" else src_path
            sprof = analyze_source_function(analyze_target, chunk_fn, cpu="local", **cc_kwargs)
            est = evaluate_cpu_cost(
                sprof, "local", working_set_kb=ws_kb, forbid_unsafe=forbid_unsafe, measured=measured,
            )
            if not sprof.available or not est.evidence_available:
                reason = est.unavailable_reason or sprof.unavailable_reason or "synthetic build failed"
                target["notes"].append(
                    f"Synthetic IR/MCA cost analysis unavailable ({reason}){rerun}."
                )
            else:
                target["regime"] = est.primary_regime
                if est.bottleneck_flags or est.prescriptions:
                    target["forensics"] = (
                        f"Static regime: {est.primary_regime} | "
                        f"flags: {', '.join(est.bottleneck_flags[:4]) or 'none'} | "
                        f"top advice: {(est.prescriptions or ['n/a'])[0]}"
                    )
                    if est.secondary_advice:
                        target["forensics"] += "\nAlso consider: " + est.secondary_advice
                if sprof.mca.loop_asm_preview and not saved_profile:
                    target["forensics"] += "\nHeuristic assembly preview: " + " ; ".join(sprof.mca.loop_asm_preview)
        except Exception as exc:
            target["notes"].append(
                f"Synthetic IR/MCA cost analysis unavailable ({exc}){rerun}."
            )
    if saved_profile:
        try:
            digest = render_compact_turn2_digest(
                src_path, fn_name, "local", working_set_kb=ws_kb,
                sampled_profile=saved_profile,
            )
            target["forensics"] = "\n\n".join(filter(None, (target["forensics"], digest)))
        except Exception as exc:
            target["notes"].append(f"Sampled release forensics unavailable: {exc}")
    return target


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val:.1f}%"


def _compiled_function_lines(hotspots: list[dict[str, Any]]) -> list[str]:
    """Totals for compiled functions whose time the table splits over several inlined rows."""
    rows: dict[str, list[dict[str, Any]]] = {}
    for h in hotspots:
        if h.get("compiled_function") and h.get("compiled_function_pct") is not None:
            rows.setdefault(h["compiled_function"], []).append(h)
    split = sorted((item for item in rows.items() if len(item[1]) > 1),
                   key=lambda item: -item[1][0]["compiled_function_pct"])[:3]
    if not split:
        return []
    parts = [f"`{name}` {members[0]['compiled_function_pct']:.1f}% (ranks {', '.join(str(m['rank']) for m in members)})"
             for name, members in split]
    return ["- **Compiled together:** the rows above are source functions. Counting everything inlined into it, "
            + "; ".join(parts) + " of all samples. Rows compiled into one function share its registers and loop, "
            "so weigh them as one target."]


def _fmt_factor(val: float | None, precision: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{precision}f}x"


def _render_turn1_brief(session: dict[str, Any]) -> str:
    base = session["baseline"]
    target = session["target"]
    # Each batch member is a separate runner launch (~2 ms here), which dominates tiny workloads.
    est_iter_s = (base["wall_ms"] + RUNNER_LAUNCH_MS) * session.get("batch", 1) * 79.0 / 1000.0
    lines: list[str] = [
        f"# CPU X-Ray Hunt Brief (`{session['session_name']}`)",
        "",
        "## Workload & Baseline",
        f"- **Command:** `{' '.join(session['original_argv'])}`",
        f"- **Working dir:** `{session['cwd']}`",
        f"- **Executable:** `{session['executable']}` (frozen baseline: `{session['frozen_baseline']}`)",
        f"- **Repo:** `{session['repo'] or 'UNAVAILABLE (pass --repo)'}`",
        f"- **Build cmd ({session['build_cmd_source']}):** `{session['build_cmd'] or 'NONE (pass --build)'}`",
        f"- **Verify cmd:** `{session['verify_cmd'] or 'exact exit + stdout + output-file SHA-256 parity'}`",
        f"- **Baseline metrics:** wall `{base['wall_ms']:.2f} ms`, "
        + (f"cycles `{base['cycles']:,}`, instructions `{base['instructions']:,}`, IPC `{base['ipc']:.3f}`, "
           if base["cycles"] > 0 else "cycles `n/a` (no hardware counters), ")
        + f"P-core `{base['pcore_cycle_share']}`, quiet `{session['host_quiet_at_hunt']}`",
        f"- **Estimated `iterate --rounds 6 --control` duration:** ~`{est_iter_s:.1f} s` (79 trials)",
    ]
    if session.get("stdin"):
        lines.append(f"- **Stdin:** frozen copy `{session['stdin']['path']}` "
                     f"({session['stdin']['size']:,} bytes, from `{session['stdin']['source']}`)")
    if session.get("batch", 1) > 1:
        lines.append(f"- **Batch:** {session['batch']} runs per timed sample ({session.get('batch_source')})")
    if session["clean_outputs"]:
        lines.append(
            "- **Tracked created outputs (auto-cleaned before/after trials & SHA-256 checked):** "
            + ", ".join(f"`{p}`" for p in session["clean_outputs"])
        )
    if session.get("warnings"):
        lines.append("- **Warnings:** " + "; ".join(session["warnings"]))
    if session.get("input_protection_limitations"):
        lines.append(f"- **Input protection scope:** {session['input_protection_limitations']}")

    by_instructions = session.get("profile_mode") == "cachegrind_instructions"
    lines.extend(["", "## Top Hotspots (Instruction Share; not time)" if by_instructions
                  else "## Top Hotspots (Amdahl Leverage)"])
    if session["hotspots"]:
        lines.append("| Rank | Function | Binary | Exclusive % | Inclusive % | 2x Speedup | Source | Top caller |")
        lines.append("|---:|---|---|---:|---:|---:|---|---|")
        for idx, h in enumerate(session["hotspots"][:8], start=1):
            loc = h.get("source_location") or "?"
            lines.append(
                f"| {idx} | `{h['function']}` | `{h.get('binary') or '?'}` | {h['exclusive_pct']:.1f}% | "
                f"{_fmt_pct(h.get('inclusive_pct'))} | {_fmt_factor(h.get('amdahl_speedup_if_2_0x'))} | `{loc}` | `{h.get('top_caller') or '?'}` |"
            )
        lines.extend(_compiled_function_lines(session["hotspots"][:8]))
    else:
        lines.append("_No non-system hotspots sampled. Use a longer input or rebuild with `-O3 -g`._")

    lines.extend(render_bottleneck(session.get("bottleneck")))

    lines.extend(["", "## Primary Target"])
    if target.get("available"):
        lines.append(
            f"- **Function:** `{target['function']}` ({target['exclusive_pct']:.1f}% exclusive, "
            f"2x -> {_fmt_factor(target.get('amdahl_speedup_if_2_0x'))}, "
            f"ceiling {_fmt_factor(target.get('amdahl_max_ceiling'), 2)})"
        )
        lines.append(f"- **Location:** `{target.get('source_file') or '?'}:{target.get('source_line') or '?'}`")
        helpers = [h for h in target.get("library_helpers") or [] if (h.get("exclusive_pct") or 0) >= 0.5]
        if helpers:  # below 0.5% (a timer interrupt, a stray PLT hit) is sampling noise
            shown = ", ".join(f"`{h['function']}` {h['exclusive_pct']:.1f}%" for h in helpers)
            lines.append(f"- **Includes library code it calls or inlines:** {shown} (of all samples). "
                         "Calling it less, or with less work per call, is the lever; the library code itself is not.")
        if target.get("regime"):
            lines.append(f"- **Modeled regime:** `{target['regime']}`")
        for note in target.get("notes") or []:
            lines.append(f"- **Note:** {note}")
        if target.get("forensics"):
            lines.extend(["", "### Forensics", "```", target["forensics"].strip()[:3000], "```"])
        if target.get("turn1_guardrails"):
            lines.extend(["", "### Guardrails", "```", target["turn1_guardrails"].strip(), "```"])
        if target.get("snippet"):
            lines.extend(["", "### Target Source", "```", target["snippet"].strip()[:8000], "```"])
    else:
        lines.append(f"- **Target unavailable:** {target.get('reason')}")

    quoted_dir = shlex.quote(session["session_dir"])
    lines.extend([
        "",
        "## Next Step (Closed-Loop Iteration)",
        "1. State one falsifiable hypothesis based on the hotspot and forensics above.",
        ("2. Bring the target's source into the repo first (see the note above), or change how the repo calls it."
         if target.get("outside_repo") else "2. Edit the target source file in the repo."),
        "3. Run:",
        "```bash",
        f"cpu-xray iterate {quoted_dir} --hypothesis '<your hypothesis>' --rounds "
        + ("6 --evidence cpu-time" if not session.get("hunt_saw_pmu") else "5")
        + " --revert-on-reject --promote",
        "```",
        "(A/A `--control` is enabled by default; pass `--no-control` only for fast unverified screening.)",
    ])
    if not session.get("hunt_saw_pmu"):
        lines.append(
            "No hardware counters on this host: `--evidence cpu-time` accepts on task-clock CPU time judged "
            "against A/A controls plus a wall-time co-gate. It is weaker than hardware evidence and is "
            "reported as `ACCEPTED_CPU_TIME`, never `ACCEPTED`."
        )
    return "\n".join(lines) + "\n"


def _resource_checks(abba: ABBAResult | None) -> dict[str, Any] | None:
    """Advisory checks beside the CPU verdict: time spent off CPU and peak-RSS growth.

    `cpu_wall_ratio` is median (user+sys CPU time) / wall per side. Below 0.7 the
    run spends much of its wall time waiting (I/O, sleeps, locks, page cache), which
    neither cycles nor CPU time measure. Peak RSS growing by more than 10% is
    reported as a memory regression to weigh against the speedup.
    """
    import statistics

    if abba is None or not abba.ok:
        return None
    out: dict[str, Any] = {"notes": []}
    for side, label in (("baseline", abba.baseline_label), ("candidate", abba.candidate_label)):
        chosen = [s for s in abba.samples if s.label == label and s.task_clock_ms is not None and s.wall_ms > 0]
        out[f"{side}_cpu_wall_ratio"] = (round(statistics.median(s.task_clock_ms / s.wall_ms for s in chosen), 3)
                                         if chosen else None)
        # Wall time includes the runner's fork/exec per run, which CPU time does not see:
        # judge waiting on the absolute off-CPU time per run as well.
        out[f"{side}_off_cpu_ms_per_run"] = (
            round(statistics.median((s.wall_ms - s.task_clock_ms) / max(1, s.batch or 1) for s in chosen), 3)
            if chosen else None)
    waiting = [side for side in ("baseline", "candidate")
               if out[f"{side}_cpu_wall_ratio"] is not None and out[f"{side}_cpu_wall_ratio"] < 0.7
               and (out[f"{side}_off_cpu_ms_per_run"] or 0.0) > WAITING_MIN_OFF_CPU_MS]
    if waiting:
        out["notes"].append(
            f"Mostly waiting: CPU time / wall is {out['baseline_cpu_wall_ratio']} (baseline) and "
            f"{out['candidate_cpu_wall_ratio']} (candidate). Time off CPU (I/O, sleeps, locks) is invisible "
            "to cycles and CPU time; check the wall-time result and run `cpu-xray syscalls -- <cmd>`.")
    rss = _abba_rss_energy(abba)
    out["baseline_rss_mb"], out["candidate_rss_mb"] = rss["baseline_rss_mb"], rss["candidate_rss_mb"]
    if rss["baseline_rss_mb"] and rss["candidate_rss_mb"]:
        growth = rss["candidate_rss_mb"] / rss["baseline_rss_mb"]
        out["rss_ratio"] = round(growth, 4)
        if growth > 1.10:
            out["notes"].append(
                f"Peak RSS grew {growth:.2f}x ({rss['baseline_rss_mb']} -> {rss['candidate_rss_mb']} MiB): "
                "weigh the memory cost against the speedup.")
    return out


def _small_gain_note(abba: ABBAResult) -> str | None:
    """Tell "no effect" apart from "a consistent gain below the bar", which need different next steps."""
    gate = abba.hardware_gate or {}
    cycles, wall = gate.get("cycles") or {}, gate.get("wall") or {}
    required, resolution = gate.get("cycles_required"), gate.get("aa_resolution")
    if gate.get("passed") or not required or resolution is None or cycles.get("lower", 0.0) <= 1.0:
        return None
    measured = f"cycles {cycles['ratio']:.4f}x, interval [{cycles['lower']:.4f}, {cycles['upper']:.4f}]"
    if cycles["lower"] <= 1 + resolution:
        return (f"Not distinguishable from drift: {measured}, while identical binaries differed by up to "
                f"{resolution:.2%} in the same run. Repeat with `--max-rounds 24 --wait-quiet-seconds 60` if the "
                "idea is still promising.")
    if wall and wall["upper"] < 1.0:
        return f"Fewer cycles ({measured}) but slower wall time ({wall['ratio']:.4f}x). Not a speedup."
    if cycles["upper"] < required:
        return (f"Consistent but too small: {measured}, required {required:.4f}x. This is not an accepted speedup, "
                "and more rounds are unlikely to change that. Combine it with another change on the same path and "
                "measure the two together, or drop it.")
    if cycles["lower"] < required:
        return (f"Consistent gain ({measured}) but the interval still reaches below the required {required:.4f}x. "
                "Repeat with `--max-rounds 24` to narrow it.")
    if wall and wall["lower"] < gate.get("wall_required", 1.0):
        return (f"Cycles clear the bar ({measured}) but wall time does not: interval [{wall['lower']:.4f}, "
                f"{wall['upper']:.4f}], required {gate['wall_required']:.4f}x. Repeat with `--max-rounds 24`.")
    return None


def _diagnose_iteration(abba: ABBAResult | None, verdict: str) -> list[str]:
    if verdict == "UNVERIFIED_CASES":
        return [
            "Acceptance withheld (`UNVERIFIED_CASES`): `--no-verify-cases` skipped `--verify` on recorded "
            "`--case` inputs. Re-run without `--no-verify-cases` so every case is checked by the semantic oracle."
        ]
    if abba is None:
        return []
    if not abba.ok:
        msg = f"Measurement did not complete ({abba.verdict}): {'; '.join(abba.warnings) or 'check host load/command'}."
        return [msg]
    if abba.verdict == "CHILD_CPU_UNACCOUNTED":
        return ["macOS counters excluded child CPU work. Run the benchmark executable directly."]
    if not abba.pmu_ok:
        line = describe_cpu_time_evidence(abba.cpu_time_evidence)
        notes = [f"Hardware PMU counters unavailable on this host ({abba.verdict})."]
        if line:
            notes.append(line + ".")
        return notes
    if verdict == "ACCEPTED":
        return [
            f"VERIFIED WIN: wall {abba.wall_speedup:.4f}x, cycles {abba.cycle_reduction_ratio:.4f}x, "
            f"ins {abba.instruction_ratio_cand_over_base:.4f}x, IPC {abba.baseline_ipc:.3f} -> {abba.candidate_ipc:.3f}. "
            "Check whether the #1 hotspot shifted before planning the next edit."
        ]
    if verdict == "SCREENED_FASTER_UNCONFIRMED":
        return [
            f"Promising screening signal (wall {abba.wall_speedup:.4f}x, cycles {abba.cycle_reduction_ratio:.4f}x), "
            "but NOT confirmed: re-run with default `--control --rounds 6 --promote` to verify and promote."
        ]
    if abba.verdict == "NOISY_OR_ECORE_DRIFT" or not abba.quiet_for_timing:
        return [f"Observed {abba.cycle_reduction_ratio:.4f}x cycles and {abba.wall_speedup:.4f}x wall. "
                "Host load, variance or core migration prevented confirmation. Retry with --wait-quiet-seconds 60."]
    small_gain = _small_gain_note(abba)
    if small_gain:
        return [small_gain]
    if verdict == "REJECTED_UNCERTAINTY":
        return [f"Point estimates ({abba.wall_speedup:.4f}x wall, {abba.cycle_reduction_ratio:.4f}x cycles) "
                "did not clear the paired interval gate. Repeat with more rounds on a quiet host."]
    if abba.instruction_ratio_cand_over_base < 0.96 and abba.candidate_ipc < abba.baseline_ipc * 0.96:
        return [
            f"Instructions dropped ({abba.instruction_ratio_cand_over_base:.3f}x) but IPC fell "
            f"({abba.baseline_ipc:.3f} -> {abba.candidate_ipc:.3f}): likely added branch mispredicts, "
            "longer serial dependency chain, or L1D/L2 cache stalls. Try branchless/ILP-widening transforms."
        ]
    if abba.instruction_ratio_cand_over_base > 1.04 and abba.cycle_reduction_ratio <= 1.01:
        return [
            f"Instruction count grew ({abba.instruction_ratio_cand_over_base:.3f}x) without enough IPC gain "
            f"({abba.baseline_ipc:.3f} -> {abba.candidate_ipc:.3f}): extra overhead outweighed the transform."
        ]
    if abba.noise_cv_pct > 8.0 or (abba.min_pcore_share is not None and abba.min_pcore_share < 0.90):
        return [
            f"Measurement noisy or migrated (CV={abba.noise_cv_pct:.2f}%, P-core={abba.min_pcore_share}): "
            "re-run with `--wait-quiet-seconds 60` on a quieter host before rejecting the idea."
        ]
    if 0.98 <= abba.cycle_reduction_ratio <= 1.02:
        return [
            "Near-parity on hardware cycles: either the edited path has low Amdahl share or the bottleneck "
            "is memory/dependency latency rather than executed instructions. Shift to data layout, prefetch/MLP, "
            "or algorithmic work reduction."
        ]
    if abba.cycle_reduction_ratio >= 1:
        return [f"Cycles improved {abba.cycle_reduction_ratio:.4f}x but the gain was unconfirmed "
                f"({abba.verdict}, wall {abba.wall_speedup:.4f}x). Check wall time and controls."]
    return [f"Cycle regression ({abba.cycle_reduction_ratio:.4f}x): revert and revise hypothesis."]


def _valgrind_version(valgrind: str) -> str:
    try:
        proc = subprocess.run([valgrind, "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return (proc.stdout or proc.stderr).strip() or "unknown"


def _simulation_report_from_dict(data: dict[str, Any]):
    from .cachegrind import SimulationReport, SimulationRow

    report = SimulationReport(available=bool(data.get("available")), command=list(data.get("command") or []))
    for name in ("unavailable_reason", "exit_code", "cache_config", "totals", "derived", "warnings", "limitations"):
        if name in data:
            setattr(report, name, data[name])
    report.functions = [SimulationRow(**row) for row in data.get("functions") or []]
    report.lines = {key: [SimulationRow(**row) for row in rows] for key, rows in (data.get("lines") or {}).items()}
    return report


def _cached_simulation(argv: list[str], *, sdir: Path, cwd: Path, stdin_path: str | None,
                       stdin_sha: str | None, clean_outputs: list[Path], timeout_s: float,
                       valgrind: str) -> tuple[Any, bool]:
    """Cachegrind report for `argv`, cached in the session by everything that determines it.

    The key covers the executable's SHA-256, the arguments, the working
    directory, the stdin hash, the Valgrind version and the simulation options,
    so a cached report is reused only for an identical run (typically the
    incumbent across iterations). Only successful reports are cached.
    """
    from .cachegrind import simulate_command

    exe = Path(argv[0]) if os.path.isabs(argv[0]) else (cwd / argv[0])
    # Files named in the arguments (an interpreter's script, input data) are part of the run too.
    arg_files: dict[str, str] = {}
    for arg in argv[1:]:
        candidate = Path(arg) if os.path.isabs(arg) else cwd / arg
        try:
            if candidate.is_file() and candidate.stat().st_size <= 64 << 20:
                arg_files[arg] = _sha256(candidate)
        except (OSError, ValueError):
            continue
    material = {
        "binary_sha256": _sha256(exe),
        "args": list(argv[1:]),
        "arg_files_sha256": arg_files,
        "cwd": str(cwd),
        "stdin_sha256": stdin_sha,
        "valgrind": _valgrind_version(valgrind),
        "options": {"cache_sim": True, "branch_sim": True, "top_k": 60},
    }
    key = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()[:24]
    cache_dir = sdir / "simulations"
    cache_path = cache_dir / f"{key}.json"
    if cache_path.is_file() and not cache_path.is_symlink():
        try:
            cached = json.loads(cache_path.read_text())
            if cached.get("key_material") == material:
                return _simulation_report_from_dict(cached["report"]), True
        except (OSError, ValueError, KeyError, TypeError):
            pass
    try:
        report = simulate_command([str(exe), *argv[1:]], cwd=cwd, top_k=60, timeout_s=timeout_s,
                                  stdin_path=stdin_path, clean_outputs=clean_outputs)
    finally:
        _clean_files(clean_outputs)
    if report.available:
        cache_dir.mkdir(exist_ok=True)
        _write_json_atomic(cache_path, {"key_material": material, "report": report.to_dict()})
    return report, False


def _iteration_simulation(mode: str, *, abba: ABBAResult, session: dict[str, Any], sdir: Path,
                          compare_argv: list[str], cand_argv: list[str], cwd: Path,
                          stdin_path: str | None, clean_outputs: list[Path], batch: int) -> dict[str, Any] | None:
    """Diagnostic Cachegrind comparison of the compared binary and the candidate.

    Never changes a verdict. `auto` runs only without hardware counters, with
    Valgrind installed and when one native run takes at most 2 s (Cachegrind is
    20-100x slower); `always` runs whenever Valgrind exists.
    """
    from .cachegrind import compare_simulations, find_valgrind

    if mode == "never":
        return None
    out: dict[str, Any] = {"mode": mode, "ran": False, "skipped_reason": None}
    valgrind = find_valgrind()
    per_run_ms = max(float(session.get("baseline", {}).get("wall_ms") or 0.0),
                     (abba.candidate_median_ms or 0.0) / max(1, batch) if abba.ok else 0.0)
    if valgrind is None:
        out["skipped_reason"] = "valgrind is not installed"
    elif mode == "auto" and abba.pmu_ok:
        out["skipped_reason"] = "hardware counters are available"
    elif mode == "auto" and per_run_ms > SIMULATE_AUTO_MAX_NATIVE_MS:
        out["skipped_reason"] = (f"one native run takes {per_run_ms:.0f} ms (> {SIMULATE_AUTO_MAX_NATIVE_MS:.0f} ms "
                                 "for --simulate auto); pass --simulate always to run anyway")
    if out["skipped_reason"]:
        return out if mode == "always" or valgrind is not None else None
    timeout_s = min(600.0, max(120.0, 150.0 * per_run_ms / 1000.0))
    stdin_sha = (session.get("stdin") or {}).get("sha256")
    common = dict(sdir=sdir, cwd=cwd, stdin_path=stdin_path, stdin_sha=stdin_sha, clean_outputs=clean_outputs,
                  timeout_s=timeout_s, valgrind=valgrind)
    base_report, base_cached = _cached_simulation(compare_argv, **common)
    cand_report, cand_cached = _cached_simulation(cand_argv, **common)
    comparison = compare_simulations(base_report, cand_report, top_k=SIMULATION_TOP_DELTAS)
    comparison.pop("limitations", None)
    out.update({"ran": True, "cached": {"compared": base_cached, "candidate": cand_cached},
                "comparison": comparison, "note": (
                    "Diagnostic only: exact instruction counts and simulated branch/cache misses for one run "
                    "of each binary. Fewer instructions is not a speedup; acceptance uses timing.")})
    return out


def _render_simulation_lines(sim: dict[str, Any] | None, compared: str) -> list[str]:
    if not sim:
        return []
    if not sim.get("ran"):
        return [f"- **Instruction counts:** not simulated ({sim.get('skipped_reason')})"]
    comparison = sim.get("comparison") or {}
    if not comparison.get("available"):
        reason = (comparison.get("candidate", {}).get("unavailable_reason")
                  or comparison.get("baseline", {}).get("unavailable_reason") or "unavailable")
        return [f"- **Instruction counts:** simulation failed ({reason})"]
    ratios = comparison.get("ratios_cand_over_base") or {}
    parts = []
    for name, label in (("Ir", "instructions"), ("Bc", "cond. branches"), ("Bcm", "mispredicts"),
                        ("D1mr", "D1 read misses"), ("DLmr", "LL read misses")):
        value = ratios.get(name)
        if value is not None:
            parts.append(f"{label} `{value:.4f}x`")
    lines = ["", f"## Instruction Counts vs `{compared}` (Cachegrind, diagnostic)",
             "- Candidate / compared: " + (", ".join(parts) or "no events"),
             f"- {sim.get('note')}"]
    deltas = [d for d in comparison.get("function_deltas") or [] if d.get("ir_delta")]
    if deltas:
        lines.append("")
        lines.append("| Function | File | Ir delta | Mispredict delta | D1 miss delta |")
        lines.append("|---|---|---:|---:|---:|")
        for d in deltas:
            mark = "" if d.get("complete") else " (in one top list only)"
            lines.append(f"| `{d['function']}`{mark} | `{d['file']}` | {d['ir_delta']:+,} | "
                         f"{d['bcm_delta']:+,} | {d['d1mr_delta']:+,} |")
    return lines



def _render_turn2_brief(session: dict[str, Any], row: dict[str, Any], history: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        f"# CPU X-Ray Iteration {row['iter']:04d} (`{row['verdict']}`)",
        "",
        f"- **Hypothesis:** {row['hypothesis'] or '(none stated)'}",
        f"- **Compared against:** `{row['compared_against']}` (iter {row['incumbent_iteration_before']})",
        f"- **Changed files:** {', '.join(f'`{f}`' for f in row['changed_files']) or '(none detected by git)'}",
        f"- **Build:** {'OK' if row['build_ok'] else 'FAILED'} ({row['build_ms']:.0f} ms)",
        f"- **Correctness / Parity:** {'PASS' if row['parity_ok'] else 'FAIL'} "
        f"(`{row.get('correctness_mode', 'byte_exact')}`)",
    ]
    if isinstance(row.get("verification"), dict):
        ver = row["verification"]
        vcases = ver.get("cases") or []
        v_done = sum(1 for r in vcases if isinstance(r, dict) and r.get("verified") is True and r.get("passed") is True)
        v_total = max(len(vcases), int(ver.get("expected_cases") or 0))
        v_status = "PASS" if ver.get("all_cases_covered") else "INCOMPLETE/FAILED"
        lines.append(
            f"- **Verification oracle:** {v_status} (`{v_done}/{v_total}` case(s) verified, mode=`{ver.get('mode')}`)"
        )
    if row.get("tolerance"):
        lines.append(f"- **Tolerance:** `{json.dumps(row['tolerance'], sort_keys=True)}`")
    if row.get("tolerance_evidence"):
        ev = row["tolerance_evidence"]
        lines.append(
            f"- **Observed error:** abs `{ev['abs']:.6g}`, rel `{ev['rel']:.3g}`, ulp `{ev['ulp']}`"
        )
    if row.get("build_recipe_changed"):
        lines.append("- **Build recipe:** changed from the session baseline (confounded; allowed explicitly).")
    cases = row.get("cases")
    if cases:
        lines.append(f"- **Recorded cases:** {cases['checked']}/{cases['total']} passed parity "
                     f"({cases['mode']}); checked, not timed. `confirm` times some of them.")
    access = row.get("file_access")
    if access:
        if access.get("available"):
            lines.append("- **File access:** " + ("candidate touches only files the baseline touches "
                                                  "(no disk cache; writes outside traced calls not covered)"
                                                  if not access.get("findings") else
                                                  f"{len(access['findings'])} path(s) only the candidate touches"))
        else:
            lines.append(f"- **File access check unavailable:** {access.get('reason')}. A candidate that caches "
                         "results on disk would run warm in timed runs.")
    if row.get("error"):
        lines.append(f"- **Failure detail:** {row['error']}")
    if row.get("abba"):
        a = row["abba"]
        if a.get("ok") and a.get("pmu_ok"):
            lines.append(
                f"- **Hardware ABBA vs `{row['compared_against']}`:** wall `{a['wall_speedup']:.4f}x`, "
                f"cycles `{a['cycle_reduction_ratio']:.4f}x`, ins `{a['instruction_ratio_cand_over_base']:.4f}x`, "
                f"IPC `{a['baseline_ipc']:.3f} -> {a['candidate_ipc']:.3f}`, "
                f"CV `{a['noise_cv_pct']:.2f}%`, P-core `{a['min_pcore_share']}`, verdict `{a['verdict']}`"
            )
        else:
            lines.append(f"- **Hardware ABBA status:** ok=`{a.get('ok')}`, pmu_ok=`{a.get('pmu_ok')}`, verdict=`{a.get('verdict')}`")
        hardware = a.get("hardware_gate") or {}
        for metric in ("wall", "cycles"):
            interval = hardware.get(metric)
            if interval:
                bar = hardware[metric + "_required"]
                lines.append(f"- **{metric} paired Student-t {hardware['confidence']:.1%} interval** "
                             f"[{interval['lower']:.4f}, {interval['upper']:.4f}]x, required {bar:.4f}x "
                             f"(margin {interval['lower'] - bar:+.4f}x).")
        for phase, aa in zip(("before", "after"), a.get("controls", [])):
            cycles = f"{aa['cycle_reduction_ratio']:.4f}x" if aa["cycle_reduction_ratio"] else "n/a"
            lines.append(f"- A/A {phase} ({aa['verdict']}, {aa['rounds']} rounds) wall {aa['wall_speedup']:.4f}x, "
                         f"cycles {cycles}.")
        uncertainty = a.get("uncertainty") or {}
        intervals = []
        for metric in ("wall", "cycles"):
            bounds = uncertainty.get(metric)
            if bounds:
                intervals.append(f"{metric} [{bounds['lower']:.4f}x, {bounds['upper']:.4f}x]")
        if intervals:
            lines.append("- **Paired 95% bootstrap intervals (advisory)** " + ", ".join(intervals))
        gate_line = describe_cpu_time_gate(row.get("cpu_time_gate"))
        if gate_line:
            lines.append(f"- **CPU-time gate vs `{row['compared_against']}`:** {gate_line}")
        cpu_line = describe_cpu_time_evidence(a.get("cpu_time_evidence"))
        if cpu_line:
            label = "CPU time (bootstrap summary, advisory; not the gate)" if gate_line else "CPU time"
            lines.append(f"- **{label} vs `{row['compared_against']}`:** {cpu_line}")
    if row.get("reverted"):
        lines.append("- **Working tree:** reverted rejected tracked edits back to last clean/promoted state.")
    else:
        lines.append("- **Working tree** left in place. No automatic revert performed.")
    if row.get("promoted"):
        lines.append("- **Promoted:** recorded as new incumbent champion (`best/` updated).")
    if row.get("coaching"):
        lines.extend(["", "## Diagnosis"])
        for note in row["coaching"]:
            lines.append(f"- {note}")
    lines.extend(_render_simulation_lines(row.get("simulation"), row["compared_against"]))
    lines.extend(["", "## Session History"])
    lines.append("| Iter | Vs | Verdict | Wall | Cycles | CPU time [95% CI] | Ins | Hypothesis |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---|")
    for h in history:
        w = f"{h['wall_speedup']:.4f}x" if h.get("wall_speedup") else "-"
        c = f"{h['cycle_reduction_ratio']:.4f}x" if h.get("cycle_reduction_ratio") else "-"
        ins = f"{h['instruction_ratio']:.4f}x" if h.get("instruction_ratio") else "-"
        vs = h.get("compared_against") or "baseline"
        hyp = (h.get("hypothesis") or "").replace("|", "/")[:72]
        ct = "-"
        gated = (h.get("cpu_time_gate") or {}).get("cpu_time")
        if gated:  # show what the gate judged (Student-t), not the bootstrap summary
            ct = f"{gated['ratio']:.4f}x [{gated['lower']:.3f}, {gated['upper']:.3f}] t"
        elif h.get("cpu_time_speedup"):
            ci = h.get("cpu_time_interval") or {}
            ct = f"{h['cpu_time_speedup']:.4f}x"
            if ci.get("lower") and ci.get("upper"):
                ct += f" [{ci['lower']:.3f}, {ci['upper']:.3f}]"
        lines.append(f"| {h['iter']} | {vs} | `{h['verdict']}` | {w} | {c} | {ct} | {ins} | {hyp} |")
    return "\n".join(lines) + "\n"


def _auto_batch(wall_ms: float) -> int:
    """Runs per timed sample so one sample lasts ~BATCH_TARGET_MS (1 for normal workloads)."""
    if not math.isfinite(wall_ms) or wall_ms <= 0 or wall_ms >= SHORT_WORKLOAD_MS:
        return 1
    return max(1, min(1000, math.ceil(BATCH_TARGET_MS / wall_ms)))


def _freeze_stdin(source: str | Path, base_dir: Path) -> dict[str, Any]:
    """Copy the workload's stdin file into the session, read-only, hashing exactly what was copied.

    Every later run reads this copy, so neither the user's file nor a candidate
    build can change the input after `hunt` (the copy is re-hashed before and
    after each measurement).
    """
    src = Path(source)
    fd = os.open(str(src.absolute()), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"--stdin must be a regular file: {source}")
        os.set_blocking(fd, True)
        dest = base_dir / FROZEN_STDIN_NAME
        digest = hashlib.sha256()
        size = 0
        with dest.open("xb") as out:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
                out.write(chunk)
                size += len(chunk)
    os.chmod(dest, 0o444)
    return {"path": str(dest), "sha256": digest.hexdigest(), "size": size, "source": str(src.absolute())}


def _session_stdin(session: dict[str, Any], sdir: Path) -> str | None:
    """Verified path of the session's frozen stdin copy, or None."""
    record = session.get("stdin")
    if not record:
        return None
    path = Path(record["path"])
    _verify_contained_binary(path, sdir / "baseline", record["sha256"], "frozen stdin")
    return str(path)


def _cachegrind_hotspots(
    argv: list[str],
    *,
    cwd: Path,
    exe_path: Path,
    native_wall_ms: float,
    clean_outputs: list[Path],
    stdin_path: str | None = None,
    project_roots: list[Path] | None = None,
) -> tuple[list[HotspotEntry], list[str]]:
    """Rank functions by exact instruction counts (Valgrind Callgrind) when time sampling is unavailable.

    Instruction share is not time share: memory-bound or mispredict-bound code is
    under-ranked, so Amdahl fields stay null. Each project function is credited
    with its own instructions plus those of library code it calls directly
    (`strlen` in a loop is charged to the loop's function); calls between
    project functions are not added. Only functions whose source file resolves
    inside a project root (repo, else working directory) are ranked.
    """
    from .cachegrind import (attribute_to_project, callgrind_command, find_valgrind, merge_callgrind,
                             parse_callgrind_output)

    if find_valgrind() is None:
        return [], []
    if native_wall_ms > FALLBACK_MAX_NATIVE_MS:
        return [], [f"INSTRUCTION_COUNT_FALLBACK_SKIPPED: one native run takes {native_wall_ms:.0f} ms; "
                    "Callgrind runs 20-100x slower. Use a smaller input or install perf."]
    roots = [root.resolve() for root in (project_roots or [cwd])]
    timeout = min(600.0, max(120.0, native_wall_ms / 1000.0 * 150.0))
    try:
        texts, reason, _ = callgrind_command(argv, cwd=cwd, timeout_s=timeout, stdin_path=stdin_path,
                                             clean_outputs=clean_outputs)
    finally:
        _clean_files(clean_outputs)
    if texts is None:
        return [], [f"INSTRUCTION_COUNT_FALLBACK_UNAVAILABLE: {reason}"]
    total, functions = merge_callgrind([parse_callgrind_output(text) for text in texts])
    if not total:
        return [], ["INSTRUCTION_COUNT_FALLBACK_UNAVAILABLE: no instructions were counted"]

    resolved_files: dict[str, Path | None] = {}

    def inside(path: Path) -> Path | None:
        try:
            resolved = path.resolve()
        except OSError:
            return None
        if resolved.is_file() and any(resolved.is_relative_to(root) for root in roots):
            return resolved
        return None

    def project_file(raw: str) -> Path | None:
        if raw in resolved_files:
            return resolved_files[raw]
        found = None
        if raw and raw != "???":
            candidates = []
            if "//" in raw:  # clang DWARF joined as `<comp_dir>//<absolute path>`
                candidates.append(Path("/" + raw.split("//", 1)[1].lstrip("/")))
            candidates += [Path(raw)] if Path(raw).is_absolute() else [root / raw for root in roots] + [cwd / raw]
            for candidate in candidates:
                found = inside(candidate)
                if found:
                    break
            if found is None and not Path(raw).is_absolute():
                # Relative to an unknown compilation directory (`../src/x.c`): match the path suffix.
                parts = [p for p in Path(raw).parts if p not in ("..", ".")]
                if parts:
                    matches = {m.resolve() for root in roots for m in root.rglob(parts[-1])
                               if m.parts[-len(parts):] == tuple(parts) and inside(m)}
                    found = matches.pop() if len(matches) == 1 else None
        resolved_files[raw] = found
        return found

    rows = attribute_to_project(total, functions, lambda raw: project_file(raw) is not None)
    # Merge GCC/LLVM clones (`f.constprop.0`, `f.cold`, `f.llvm.123`) and recursion levels (`f'2`).
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        path = project_file(row["file"])
        if path is None or not row["attributed_ir"]:
            continue
        bare = _GCC_CLONE_SUFFIX.sub("", re.sub(r"'\d+$", "", short_symbol_leaf(row["function"]))) or row["function"]
        slot = merged.get((bare, str(path)))
        if slot is None:
            merged[(bare, str(path))] = dict(row, bare=bare, path=path)
        else:
            if row["attributed_ir"] > slot["attributed_ir"]:
                slot["hot_line"], slot["function"] = row["hot_line"], row["function"]
            for name in ("self_ir", "library_ir", "attributed_ir"):
                slot[name] += row[name]
            slot["inclusive_ir"] = min(total, max(slot["inclusive_ir"], row["inclusive_ir"]))
    entries: list[HotspotEntry] = []
    for row in sorted(merged.values(), key=lambda r: r["attributed_ir"], reverse=True)[:60]:
        share = 100.0 * row["attributed_ir"] / total
        inclusive = 100.0 * row["inclusive_ir"] / total
        line = row["hot_line"]
        entries.append(HotspotEntry(
            rank=len(entries) + 1, symbol=row["function"], demangled=row["function"], bare_name=row["bare"],
            binary=str(exe_path), exclusive_pct=round(share, 2), inclusive_pct=round(inclusive, 2),
            exclusive_weight=float(row["attributed_ir"]), inclusive_weight=float(row["inclusive_ir"]),
            top_caller="", source_location=f"{row['path']}:{line}" if line else str(row["path"]),
            amdahl_speedup_if_1_5x=None, amdahl_speedup_if_2_0x=None, amdahl_max_ceiling=None,
        ))
    attributed_library = sum(r["library_ir"] for r in merged.values())
    warnings = [
        "HOTSPOTS_FROM_INSTRUCTION_COUNTS: time sampling found no actionable hotspot, so functions are ranked "
        "by exact Callgrind instruction counts. Instruction share is not time share (memory- and "
        "mispredict-bound code ranks low); Amdahl estimates are unavailable.",
        f"LIBRARY_INSTRUCTIONS_ATTRIBUTED({100.0 * attributed_library / total:.1f}%): instructions in "
        "libc/runtime/standard-library code are credited to the project function that called it directly, "
        "minus any part spent in project callbacks (qsort comparators, closures).",
        "VALGRIND_CPU_DISPATCH: Valgrind reports a different CPU, so runtime-dispatched code (glibc ifuncs, "
        "hand-written SIMD dispatch) may take a different path than native runs.",
    ]
    if len(texts) > 1:
        warnings.append(f"MULTIPLE_PROCESSES({len(texts)}): counts from the command and its child processes "
                        "are combined.")
    if not entries:
        warnings.append("INSTRUCTION_COUNT_FALLBACK_EMPTY: no counted function has a source file inside the "
                        "project (build with -g and keep sources in place).")
    return entries, warnings


def _session_started(session: dict[str, Any]) -> float | None:
    """When the session began: the status-change time of the frozen baseline copy (set by the copy)."""
    try:
        return Path(session["frozen_baseline"]).stat().st_ctime
    except (OSError, KeyError):
        return None


def _run_case(argv: list[str], *, cwd: Path, stdin_path: str | None, timeout_s: float, outputs: list[Path],
              stdout_path: Path, exe_paths: tuple[str, ...]) -> dict[str, Any]:
    """Run one recorded case (no counters): exit code, stdout/stderr hashes and created output files."""
    _clean_files(outputs)
    stdin_handle = open(stdin_path, "rb") if stdin_path is not None else None  # noqa: SIM115
    started = time.monotonic()
    try:
        with stdout_path.open("wb") as out:
            proc = subprocess.run(argv, cwd=str(cwd), stdin=stdin_handle or subprocess.DEVNULL, stdout=out,
                                  stderr=subprocess.PIPE, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"error": f"timed out after {timeout_s:g}s"}
    except OSError as exc:
        return {"error": f"failed to start: {exc}"}
    finally:
        if stdin_handle is not None:
            stdin_handle.close()
    if proc.returncode < 0:
        return {"error": f"killed by signal {-proc.returncode}"}
    stderr = proc.stderr
    # Error messages name argv[0], which differs between the frozen baseline and the candidate.
    for exe in exe_paths:
        stderr = stderr.replace(exe.encode(), b"<exe>")
    files = {}
    for path in outputs:
        if path.is_file() and not path.is_symlink():
            files[str(path)] = _sha256(path)
    return {
        "exit_code": proc.returncode,
        "wall_ms": round((time.monotonic() - started) * 1000.0, 1),
        "stdout_sha256": _sha256(stdout_path),
        "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
        "output_files": files,
    }


def _record_cases(raw_cases: list[str], *, primary_args: list[str], frozen_exe: Path, work_cwd: Path,
                  stdin_path: str | None, timeout_s: float, primary_outputs: list[Path],
                  scratch: Path, verify_cmd: str | None = None) -> list[dict[str, Any]]:
    """Run each `--case` twice on the frozen baseline and record what parity checks need."""
    records: list[dict[str, Any]] = []
    seen = {tuple(primary_args)}
    for raw in raw_cases:
        args = shlex.split(raw)
        if tuple(args) in seen:
            continue
        seen.add(tuple(args))
        index = len(records) + 1
        argv = [str(frozen_exe), *args]
        _reject_known_destructive_argv([argv[0], *args], context=f"--case #{index} ({raw})", cwd=work_cwd)
        candidates, _, flagged = _candidate_output_paths(argv, work_cwd, None)
        collisions = sorted(str(p) for p in candidates if p in set(primary_outputs))
        if collisions:
            raise ValueError(f"--case #{index} ({raw}) writes the primary command's output {collisions[0]}; "
                             "give it a different output path")
        _clean_files(primary_outputs)
        before = _snapshot_paths(candidates)
        for path in flagged:
            if before[path][0]:
                raise ValueError(f"--case #{index} ({raw}): output path already exists: {path}")
        created = [p for p in candidates if not before[p][0]]
        runs = []
        try:
            with _ProtectedInputs(candidates, set()) as guard:
                for attempt in range(2):
                    if attempt == 1:
                        # Record only paths the baseline really created (not inputs a failing case named).
                        created = [p for p in created if os.path.lexists(p)]
                    run = _run_case(argv, cwd=work_cwd, stdin_path=stdin_path, timeout_s=timeout_s, outputs=created,
                                    stdout_path=scratch / f"case_{index}_{attempt}.out", exe_paths=(str(frozen_exe),))
                    if "error" in run:
                        guard.restore_all()
                        raise ValueError(f"--case #{index} ({raw}) {run['error']} on the baseline")
                    after = _snapshot_paths(candidates)
                    for path in candidates:
                        existed, size0, mtime0, inode0, _ = before[path]
                        if existed and (
                            not after[path][0]
                            or (size0, mtime0, inode0) != after[path][1:4]
                            or guard.changed_content(path)
                        ):
                            guard.restore_all()
                            raise ValueError(f"--case #{index} ({raw}) deleted or modified pre-existing file {path}")
                    runs.append(run)
            first, second = runs
            if first["exit_code"] != second["exit_code"]:
                raise ValueError(f"--case #{index} ({raw}) exits {first['exit_code']} then {second['exit_code']} "
                                 "on the baseline: it is not deterministic")
            if first["stdout_sha256"] != second["stdout_sha256"] or first["output_files"] != second["output_files"]:
                raise ValueError(f"--case #{index} ({raw}) produces different output on two baseline runs "
                                 "(times, PIDs, addresses?): make it deterministic or drop it")
            if verify_cmd and first["exit_code"] == 0:
                v_ok, v_err, _ = _run_verify_oracle(
                    verify_cmd, timeout_s=timeout_s, cwd=work_cwd,
                    cand_stdout=scratch / f"case_{index}_1.out",
                    case_kind="recorded", case_index=index, case_args=raw,
                    output_files=created,
                )
                if not v_ok:
                    raise ValueError(f"--case #{index} ({raw}) baseline {v_err}")
        finally:
            _clean_files(created)
            for attempt in range(2):
                (scratch / f"case_{index}_{attempt}.out").unlink(missing_ok=True)
        records.append({
            "raw": raw, "args": args, "exit_code": first["exit_code"],
            "wall_ms": min(first["wall_ms"], second["wall_ms"]),
            "stdout_sha256": first["stdout_sha256"],
            "stderr_sha256": first["stderr_sha256"] if first["exit_code"] != 0 else None,
            "stderr_stable": first["stderr_sha256"] == second["stderr_sha256"],
            "output_files": [{"path": p, "sha256": h} for p, h in sorted(first["output_files"].items())],
            "created_outputs": [str(p) for p in created],
        })
    return records


def _check_cases(session: dict[str, Any], *, cand_exe: str, work_cwd: Path, stdin_path: str | None,
                 timeout_s: float, scratch: Path, tol: dict[str, Any] | None, allow_different_output: bool,
                 verify_cmd: str | None, verify_cases: bool,
                 verify_records: list[dict[str, Any]] | None = None) -> tuple[str | None, dict[str, Any]]:
    """Parity-check every recorded case on the candidate. Returns (error or None, summary)."""
    cases = session.get("cases") or []
    if allow_different_output:
        mode = "exit code and --verify" if verify_cases and verify_cmd else "exit code only"
    else:
        mode = "typed tolerance" if tol is not None else "byte-exact"
    summary = {"checked": 0, "total": len(cases), "mode": mode, "timed": False}
    primary_outputs = [Path(p) for p in session.get("clean_outputs") or []]
    frozen = session["frozen_baseline"]
    for index, case in enumerate(cases, start=1):
        label = f"case #{index} ({case['raw']})"
        outputs = [Path(p) for p in case.get("created_outputs") or []]
        _clean_files(primary_outputs)
        out = scratch / f"case_{index}_cand.out"
        base_out = scratch / f"case_{index}_base.out"
        cand_argv = [cand_exe, *case["args"]]
        case_cands, _, _ = _candidate_output_paths(cand_argv, work_cwd, None)
        case_explicit = set(outputs) | set(primary_outputs)
        case_pre = _snapshot_paths(case_cands)
        try:
            with _ProtectedInputs(case_cands, case_explicit) as case_guard:
                run = _run_case(cand_argv, cwd=work_cwd, stdin_path=stdin_path, timeout_s=timeout_s,
                                outputs=outputs, stdout_path=out, exe_paths=(cand_exe, frozen))
                case_post = _snapshot_paths(case_cands)
                for p_in in case_cands:
                    if case_pre[p_in][0] and p_in not in case_explicit:
                        if (
                            not case_post[p_in][0]
                            or case_pre[p_in][1:4] != case_post[p_in][1:4]
                            or case_guard.changed_content(p_in)
                        ):
                            case_guard.restore_all()
                            return (
                                f"{label}: candidate deleted or modified pre-existing input file {p_in} "
                                "(restored from staging backup)",
                                summary,
                            )
            if "error" in run:
                return f"{label}: candidate {run['error']}", summary
            if run["exit_code"] != case["exit_code"]:
                return f"{label}: candidate exits {run['exit_code']}, baseline exits {case['exit_code']}", summary
            if not allow_different_output:
                # Output files are compared exactly in both modes (--tolerance covers stdout only),
                # before a tolerance baseline re-run cleans them.
                expected = {r["path"]: r["sha256"] for r in case.get("output_files") or []}
                if run["output_files"] != expected:
                    return f"{label}: candidate output files differ from the frozen baseline", summary
                if tol is None:
                    if run["stdout_sha256"] != case["stdout_sha256"]:
                        return f"{label}: candidate stdout differs from the frozen baseline", summary
                else:
                    base = _run_case([frozen, *case["args"]], cwd=work_cwd, stdin_path=stdin_path,
                                     timeout_s=timeout_s, outputs=outputs, stdout_path=base_out,
                                     exe_paths=(frozen,))
                    if "error" in base:
                        return f"{label}: frozen baseline {base['error']}", summary
                    comparison = compare_stdout(_read_stdout_for_tolerance(base_out),
                                                _read_stdout_for_tolerance(out), tol)
                    if not comparison["ok"]:
                        return f"{label}: candidate stdout exceeds typed tolerance: {comparison['detail']}", summary
                if case.get("stderr_sha256") and case.get("stderr_stable") \
                        and run["stderr_sha256"] != case["stderr_sha256"]:
                    return f"{label}: candidate error output (stderr) differs from the frozen baseline", summary
                if verify_cmd and case.get("exit_code") == 0:
                    if verify_cases:
                        v_ok, v_err, v_rec = _run_verify_oracle(
                            verify_cmd, timeout_s=timeout_s, cwd=work_cwd, cand_stdout=out,
                            case_kind="recorded", case_index=index, case_args=case["raw"],
                            output_files=outputs, base_stdout=base_out if base_out.is_file() else None,
                        )
                        if verify_records is not None:
                            verify_records.append(v_rec)
                        if not v_ok:
                            return f"{label}: {v_err}", summary
                    elif verify_records is not None:
                        verify_records.append({
                            "kind": "recorded", "index": index, "args": case["raw"],
                            "output_files": [str(p) for p in outputs],
                            "verified": False, "passed": None, "reason": "oracle_disabled_for_recorded_cases",
                        })
            elif case.get("exit_code") == 0:
                if verify_cases and verify_cmd:
                    v_ok, v_err, v_rec = _run_verify_oracle(
                        verify_cmd, timeout_s=timeout_s, cwd=work_cwd, cand_stdout=out,
                        case_kind="recorded", case_index=index, case_args=case["raw"],
                        output_files=outputs,
                    )
                    if verify_records is not None:
                        verify_records.append(v_rec)
                    if not v_ok:
                        return f"{label}: {v_err}", summary
                elif verify_records is not None:
                    verify_records.append({
                        "kind": "recorded", "index": index, "args": case["raw"],
                        "output_files": [str(p) for p in outputs],
                        "verified": False, "passed": None, "reason": "oracle_disabled_for_recorded_cases",
                    })
        finally:
            base_out.unlink(missing_ok=True)
            out.unlink(missing_ok=True)
            _clean_files(outputs)
        summary["checked"] += 1
    return None, summary


def _forensics_compiler_note(exe: Path, bottleneck: dict[str, Any]) -> str | None:
    if recorded_compiler(exe) != "gcc":
        return None
    return ("The regime and top advice come from a clang rebuild of this function, but the release binary appears "
            "to be built with GCC, whose code can differ."
            + (" Trust the measured section where they disagree." if bottleneck.get("available") else ""))


def _measure_bottleneck(argv: list[str], *, exe: Path, wall_ms: float, cwd: Path, stdin_path: str | None,
                        clean_outputs: list[Path], timeout_s: float) -> dict[str, Any]:
    """Advisory evidence only: a failure here must never fail the hunt."""
    if wall_ms > MAX_BOTTLENECK_WALL_MS:
        return {"available": False, "reason": f"workload runs {wall_ms / 1000:.0f} s; three more runs were skipped"}
    try:
        return measure_bottleneck(argv, exe=exe, cwd=cwd, stdin_path=stdin_path, clean_outputs=clean_outputs,
                                  timeout_s=timeout_s, cpu_has_avx=host_has_avx())
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"[:300]}


def hunt_command(
    argv: list[str],
    *,
    output: str | Path | None = None,
    cwd: str | Path | None = None,
    repo: str | Path | None = None,
    build_cmd: str | None = None,
    verify_cmd: str | None = None,
    output_files: list[str] | None = None,
    compile_commands: str | Path | None = None,
    sample_seconds: int = 2,
    warmup_seconds: float = 0.0,
    use_instructions: bool = False,
    target_function: str | None = None,
    target_rank: int = 1,
    timeout_seconds: float = 60.0,
    stdin_path: str | Path | None = None,
    batch: int | None = None,
    cases: list[str] | None = None,
    canary_cmd: str | None = None,
) -> dict[str, Any]:
    """Initialize a closed-loop optimization session from a single workload command.

    `cases` are extra argument strings for the same executable (`--case`). Each
    runs twice on the frozen baseline; its exit code and outputs are recorded,
    `iterate` checks them for parity (not timed) and `confirm` times some.

    `stdin_path` is copied read-only into the session and fed to every run.
    `batch` is the number of runs per timed sample; by default it is chosen so a
    sample of a short (< 80 ms) workload lasts about 300 ms.
    """
    if batch is not None and (type(batch) is not int or batch < 1):
        raise ValueError("batch must be a positive integer")
    if not argv or not argv[0].strip():
        raise ValueError(
            "hunt requires a workload command after `--` (e.g. `cpu-xray hunt -- ./zstd -19 x.txt -o out.zst`)"
        )
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    if verify_cmd is not None and not verify_cmd.strip():
        raise ValueError("--verify command must not be empty")
    work_cwd = Path(cwd).resolve(strict=True) if cwd is not None else Path.cwd().resolve()
    _reject_known_destructive_argv(argv, context="hunt", cwd=work_cwd)
    exe_path, invoked_name = _resolve_executable(argv[0], work_cwd)

    # Pre-check repo before creating session_dir so git status is clean and dynamic deps checked early.
    pre_repo = Path(repo).resolve(strict=True) if repo is not None else _find_repo_root([exe_path.parent])
    dyn_hazards = _check_local_dynamic_deps(exe_path, pre_repo)
    if dyn_hazards:
        raise ValueError(
            "executable links in-repo or relative shared libraries that invalidate frozen-baseline ABBA: "
            + ", ".join(dyn_hazards[:4])
            + ". Build a statically linked binary (e.g. `-DBUILD_SHARED_LIBS=OFF` or `make -C programs zstd-nomt`) and retry."
        )

    if output is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base_out = Path(tempfile.gettempdir()) / "cpu-xray-hunts" / f"{invoked_name}-{stamp}"
        session_dir = base_out.resolve()
        suffix_n = 1
        while session_dir.exists():
            session_dir = Path(f"{base_out}-{suffix_n}").resolve()
            suffix_n += 1
    else:
        session_dir = Path(output).resolve()
    if session_dir.exists():
        raise ValueError(f"session output directory already exists: {session_dir}")

    cand_outs, explicit_outs, flagged_outs = _candidate_output_paths(argv, work_cwd, output_files)
    pre_snap = _snapshot_paths(cand_outs)
    # Fail fast if a -o/--output target ALREADY exists before hunt (prevents silent parity bypass!).
    for fp in flagged_outs:
        if fp not in explicit_outs and pre_snap[fp][0]:
            raise ValueError(
                f"output path already exists before `hunt`: {fp}. "
                "Remove it first or explicitly pass `--output-file` so parity and cleanup are unambiguous."
            )

    host = query_host_status()
    warnings: list[str] = []
    if host.get("quiet_for_timing") is not True:
        warnings.append(f"HIGH_HOST_LOAD(loadavg_1m={host.get('loadavg_1m')})")

    # Snapshot git status BEFORE creating session_dir or writing workload outputs!
    pre_is_git, pre_git_root, pre_git_clean, pre_git_head, pre_untracked = _git_info(pre_repo)

    session_dir.parent.mkdir(parents=True, exist_ok=True)
    session_dir.mkdir(parents=True, exist_ok=False)
    try:
        base_dir = session_dir / "baseline"
        base_dir.mkdir()
        (session_dir / "iterations").mkdir()
        if stdin_path is not None and FROZEN_STDIN_NAME in {exe_path.name, invoked_name, Path(argv[0]).name}:
            raise ValueError(f"the workload executable may not be named {FROZEN_STDIN_NAME} "
                             "(reserved for the frozen stdin copy)")
        stdin_record = _freeze_stdin(stdin_path, base_dir) if stdin_path is not None else None
        frozen_stdin = stdin_record["path"] if stdin_record else None

        # 1. Freeze unmodified baseline binary FIRST (+ adjacent .dSYM if present),
        #    preserving multicall argv[0] basename (e.g. unzstd -> zstd).
        frozen_exe = base_dir / invoked_name
        shutil.copy(exe_path, frozen_exe)  # not copy2: macOS forbids copying the flags of its own programs
        frozen_sha = _sha256(frozen_exe)
        frozen_dsym: Path | None = None
        orig_dsym = Path(str(exe_path) + ".dSYM")
        if orig_dsym.is_dir() and not orig_dsym.is_symlink():
            frozen_dsym = base_dir / (invoked_name + ".dSYM")
            shutil.copytree(orig_dsym, frozen_dsym)

        baseline_argv = [str(frozen_exe), *argv[1:]]
        # Candidate argv preserves invoked symlink path if multicall basename differed!
        invoked_exe_path = (
            _normalize_no_follow(argv[0], work_cwd) if "/" in argv[0] else Path(shutil.which(argv[0]) or str(exe_path))
        )
        candidate_argv = [str(invoked_exe_path if invoked_name != exe_path.name else exe_path), *argv[1:]]

        # 2. Baseline dry-run on FROZEN binary (smoke-tests frozen copy + captures exact oracles).
        _clean_files(list(explicit_outs))
        stdout_file = base_dir / "baseline_stdout.bin"
        with _ProtectedInputs(cand_outs, explicit_outs) as input_guard:
            sample = exec_with_counters(
                baseline_argv, label="baseline_hunt", cwd=work_cwd,
                stdout_path=stdout_file, timeout_s=timeout_seconds, stdin_path=frozen_stdin,
            )
            if sample.timed_out or sample.exit_code != 0:
                input_guard.restore_all()
                raise ValueError(
                    f"baseline command failed (exit={sample.exit_code}, timed_out={sample.timed_out}): "
                    f"{sample.error or 'check arguments or remove pre-existing output file'}"
                )
            stdout_sha = _sha256(stdout_file)
            stdout_size = stdout_file.stat().st_size

            # Check for destructive input removal or unexpected in-place mutation BEFORE cleaning anything!
            post_snap = _snapshot_paths(cand_outs)
            for p in cand_outs:
                existed_before, sz0, mt0, ino0, _ = pre_snap[p]
                exists_after, sz1, mt1, ino1, is_lnk1 = post_snap[p]
                if existed_before and p not in explicit_outs:
                    if not exists_after:
                        input_guard.restore_all()
                        raise ValueError(
                            f"workload deleted pre-existing input file `{p}` (e.g. `gzip`/`zstd --rm`); "
                            "original file was restored from staging backup. "
                            "Use a non-destructive command (e.g. `gzip -k` or `zstd -o out.zst`) for repeatable benchmarking."
                        )
                    if (sz0, mt0, ino0) != (sz1, mt1, ino1) or input_guard.changed_content(p):
                        input_guard.restore_all()
                        raise ValueError(
                            f"workload modified pre-existing file `{p}` in place; "
                            "original file was restored from staging backup. "
                            "Remove pre-existing outputs before `hunt` or pass `--output-file` explicitly."
                        )
                if not existed_before and exists_after and is_lnk1:
                    input_guard.restore_all()
                    raise ValueError(f"workload created a symlink at output path `{p}`; refusing to track symlinks.")

        recorded_outputs: list[dict[str, Any]] = []
        clean_outputs: list[Path] = []
        for p in cand_outs:
            existed_before = pre_snap[p][0]
            exists_after, size_after, _, _, is_lnk1 = post_snap[p]
            if not exists_after or is_lnk1:
                continue
            created = not existed_before
            if created or p in explicit_outs:
                recorded_outputs.append({
                    "path": str(p),
                    "sha256": _sha256(p),
                    "size": size_after,
                    "created_by_command": created,
                })
                clean_outputs.append(p)

        if verify_cmd:
            v_ok, v_err, _ = _run_verify_oracle(
                verify_cmd, timeout_s=timeout_seconds, cwd=work_cwd, cand_stdout=stdout_file,
                case_kind="primary", case_index=0, case_args=shlex.join(argv[1:]),
                output_files=clean_outputs,
            )
            if not v_ok:
                raise ValueError(f"baseline {v_err}")
        stdout_file.unlink(missing_ok=True)
        case_records = _record_cases(
            list(cases or []), primary_args=list(argv[1:]), frozen_exe=frozen_exe, work_cwd=work_cwd,
            stdin_path=frozen_stdin, timeout_s=timeout_seconds, primary_outputs=clean_outputs,
            scratch=base_dir, verify_cmd=verify_cmd)

        # 3. Profile live hotspots on the frozen baseline.
        hotspot_report = discover_hotspots_live(
            baseline_argv, cwd=work_cwd, sample_seconds=sample_seconds,
            warmup_seconds=warmup_seconds, top_k=12,
            clean_outputs=clean_outputs, timeout_s=timeout_seconds, stdin_path=frozen_stdin,
            # Charge libc/kernel time (`memcmp`, `read`) to the project function that called it.
            attribute_library=True,
        )
        sample_hotspots = list(hotspot_report.hotspots)
        warnings.extend(hotspot_report.warnings)
        profile_mode = hotspot_report.mode
        hotspots = list(sample_hotspots)
        saved_profile: str | None = None
        site_locs: dict[str, tuple[str, int]] = {}
        site_paths: list[Path] = []

        # Preserve any file:line already found by sample before optional xctrace/perf overlay.
        for h in sample_hotspots:
            sf, ln = _parse_source_location(h.source_location)
            if sf and Path(sf).is_absolute() and Path(sf).is_file():
                site_locs[_hotspot_name(h)] = (str(Path(sf).resolve()), ln or 0)
                if h.bare_name:
                    site_locs.setdefault(h.bare_name, (str(Path(sf).resolve()), ln or 0))

        actionable_sample = [h for h in hotspots if _is_actionable_hotspot(h)]
        fallback_warnings: list[str] = []
        if frozen_stdin is not None and (use_instructions or not actionable_sample):
            if use_instructions:
                warnings.append("INSTRUCTIONS_UNAVAILABLE: exact-instruction capture does not support --stdin yet.")
        elif use_instructions or not actionable_sample:
            try:
                from .trace_instructions import discover_hot_instructions_live

                inst_rep = discover_hot_instructions_live(
                    baseline_argv, cwd=work_cwd, sample_seconds=sample_seconds,
                    warmup_seconds=warmup_seconds, debug_file=frozen_dsym,
                    clean_outputs=clean_outputs, timeout_s=timeout_seconds, attribute_library=True,
                )
                extra_map, extra_paths = _index_sampled_site_locations(inst_rep)
                site_locs.update(extra_map)
                site_paths.extend(extra_paths)
                if inst_rep.hotspots:
                    prof_path = base_dir / "profile.json"
                    _write_json_atomic(prof_path, inst_rep.to_dict())
                    saved_profile = str(prof_path)
                    profile_mode = inst_rep.mode
                    if use_instructions or not actionable_sample:
                        hotspots = list(inst_rep.hotspots)
                elif use_instructions:
                    warnings.extend(inst_rep.warnings)
                if not use_instructions:
                    fallback_warnings = list(inst_rep.warnings)
            except Exception as exc:
                (warnings if use_instructions else fallback_warnings).append(f"INSTRUCTIONS_UNAVAILABLE: {exc}")

        # Clean ephemeral scratch outputs after profiling so no truncated file lingers.
        _clean_files(clean_outputs)

        # 3b. No time-sampled actionable hotspot (no perf, VM, too short): rank by
        #     exact instruction counts instead of returning an empty brief.
        if not any(_is_actionable_hotspot(h) for h in hotspots):
            cg_hotspots, cg_warnings = _cachegrind_hotspots(
                baseline_argv, cwd=work_cwd, exe_path=exe_path, native_wall_ms=sample.wall_ms,
                clean_outputs=clean_outputs, stdin_path=frozen_stdin,
                project_roots=[pre_repo] if pre_repo is not None else [work_cwd],
            )
            warnings.extend(cg_warnings)
            if cg_hotspots:
                hotspots = cg_hotspots
                profile_mode = "cachegrind_instructions"
            else:
                warnings.extend(w for w in fallback_warnings if w not in warnings)  # why there is nothing to show

        effective_batch = batch if batch is not None else _auto_batch(sample.wall_ms)
        if sample.wall_ms < SHORT_WORKLOAD_MS:
            warnings.append(
                f"SHORT_WORKLOAD({sample.wall_ms:.1f}ms): each timed sample runs the command "
                f"{effective_batch}x (--batch). Startup is part of every run; a larger input is still "
                "better when the goal is the steady-state hot path."
            )
        elif sample.wall_ms > 3000.0:
            est_min = sample.wall_ms * 79.0 / 60000.0
            warnings.append(
                f"LONG_WORKLOAD({sample.wall_ms:.0f}ms): `iterate --rounds 6 --control` (79 trials) "
                f"will take ~{est_min:.1f} min. Size the iteration input to ~0.3-2.0s for rapid iteration."
            )

        # 4. Auto-detect repo/build, confirm dynamic deps with detected repo, extract #1 target.
        detected_repo, detected_build, build_source = _detect_repo_and_build(
            exe_path, hotspots, repo, build_cmd, site_paths=site_paths,
        )
        if detected_repo is not None and detected_repo != pre_repo:
            dyn_hazards = _check_local_dynamic_deps(exe_path, detected_repo)
            if dyn_hazards:
                raise ValueError(
                    "executable links in-repo shared libraries that invalidate frozen-baseline ABBA: "
                    + ", ".join(dyn_hazards[:4])
                    + ". Build a static binary and retry."
                )
            is_git, git_root, git_clean, git_head, init_untracked = _git_info(detected_repo)
        else:
            is_git, git_root, git_clean, git_head, init_untracked = (
                pre_is_git, pre_git_root, pre_git_clean, pre_git_head, pre_untracked,
            )

        cc_path = Path(compile_commands).resolve(strict=True) if compile_commands else None
        target = _extract_target_brief(
            hotspots, detected_repo, exe_path, target_function, target_rank,
            invoked_name=invoked_name, saved_profile=saved_profile,
            extra_locs=site_locs, compile_commands=cc_path,
            measured={"ipc": sample.ipc if sample.pmu_ok else 0, "peak_rss_mb": sample.peak_rss_mb},
        )

        # 4b. What limits the release binary, measured rather than modeled.
        bottleneck = _measure_bottleneck(baseline_argv, exe=frozen_exe, wall_ms=sample.wall_ms, cwd=work_cwd,
                                         stdin_path=frozen_stdin, clean_outputs=clean_outputs,
                                         timeout_s=timeout_seconds)
        if target.get("regime") and target.get("forensics"):
            note = _forensics_compiler_note(frozen_exe, bottleneck)
            if note:
                target["notes"].append(note)

        # Fill source_location on serialized hotspot rows when sampled_code provided full paths.
        hotspot_rows: list[dict[str, Any]] = []
        for h in hotspots[:12]:
            h_name = _hotspot_name(h)
            loc = h.source_location
            if not loc and h_name in site_locs:
                fp, ln = site_locs[h_name]
                loc = f"{fp}:{ln}" if ln else fp
            hotspot_rows.append({
                "rank": h.rank,
                "function": h_name,
                "bare_name": h.bare_name,
                "symbol": h.symbol,
                "binary": h.binary,
                "exclusive_pct": h.exclusive_pct,
                "inclusive_pct": h.inclusive_pct,
                "top_caller": h.top_caller,
                "amdahl_speedup_if_2_0x": h.amdahl_speedup_if_2_0x,
                "amdahl_max_ceiling": h.amdahl_max_ceiling,
                "source_location": loc,
                "source_path": h.source_path,
                "compiled_function": h.compiled_function,
                "compiled_function_pct": h.compiled_function_pct,
            })

        session: dict[str, Any] = {
            "version": SESSION_VERSION,
            "session_name": session_dir.name,
            "session_dir": str(session_dir),
            "cwd": str(work_cwd),
            "original_argv": list(argv),
            "executable": str(exe_path),
            "invoked_name": invoked_name,
            "frozen_baseline": str(frozen_exe),
            "frozen_baseline_sha256": frozen_sha,
            "frozen_dsym": str(frozen_dsym) if frozen_dsym else None,
            "incumbent_binary": str(frozen_exe),
            "incumbent_sha256": frozen_sha,
            "incumbent_iteration": 0,
            "baseline_argv": baseline_argv,
            "candidate_argv": candidate_argv,
            "repo": str(detected_repo) if detected_repo else None,
            "git_root": str(git_root) if git_root else None,
            "build_cmd": detected_build,
            "build_cmd_sha256": _sha256_text(detected_build) if detected_build else None,
            "build_cmd_source": build_source,
            "verify_cmd": verify_cmd,
            "canary_cmd": canary_cmd.strip() if canary_cmd and canary_cmd.strip() else None,
            "is_git_repo": is_git,
            "git_clean_at_start": git_clean,
            "git_head_at_start": git_head,
            "initial_untracked": init_untracked,
            "clean_outputs": [str(p) for p in clean_outputs],
            "output_files": recorded_outputs,
            "profile_mode": profile_mode,
            "saved_profile": saved_profile,
            "host_quiet_at_hunt": host.get("quiet_for_timing") is True,
            "stdin": stdin_record,
            "batch": effective_batch,
            "batch_source": "explicit" if batch is not None else "auto",
            "hunt_saw_pmu": sample.pmu_ok,
            # Locale variables change what many tools do (grep's [a-z] in UTF-8 is 6x slower
            # than in C); iterate and confirm refuse to measure under different ones.
            "workload_env": workload_env(),
            "input_protection_limitations": _INPUT_PROTECTION_LIMITATION,
            "warnings": warnings,
            "baseline": {
                "exit_code": sample.exit_code,
                "stdout_sha256": stdout_sha,
                "stdout_bytes": stdout_size,
                "wall_ms": sample.wall_ms,
                "cycles": sample.cycles,
                "instructions": sample.instructions,
                "ipc": sample.ipc,
                "pcore_cycle_share": sample.pcore_cycle_share,
                "pmu_ok": sample.pmu_ok,
                "residency_known": sample.residency_known,
            },
            "hotspots": hotspot_rows,
            "bottleneck": bottleneck,
            "target": target,
            "best_iteration": None,
            "cases": case_records,
        }
        brief = _render_turn1_brief(session)
        _write_text_atomic(session_dir / "turn1_brief.md", brief)
        _write_json_atomic(session_dir / "session.json", session)
        _write_json_atomic(session_dir / "history.json", [])
        return {
            "ok": True,
            "session_dir": str(session_dir),
            "brief_path": str(session_dir / "turn1_brief.md"),
            "session": session,
        }
    except BaseException:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise


_WORKLOAD_ENV_RE = re.compile(r"^(LANG|LANGUAGE|LC_[A-Z]+)$")


def workload_env() -> dict[str, str]:
    """The locale variables of this process, which every measured run inherits."""
    return {key: value for key, value in sorted(os.environ.items()) if _WORKLOAD_ENV_RE.match(key)}


def _check_workload_env(session: dict[str, Any]) -> None:
    recorded = session.get("workload_env")
    if recorded is None:  # sessions recorded before this check
        return
    current = workload_env()
    if current == recorded:
        return
    changed = sorted(set(recorded) | set(current))
    detail = ", ".join(f"{key}: hunt {recorded.get(key, '(unset)')!r}, now {current.get(key, '(unset)')!r}"
                       for key in changed if recorded.get(key) != current.get(key))
    exports = " ".join(f"{key}={shlex.quote(value)}" for key, value in recorded.items())
    extra = sorted(set(current) - set(recorded))
    fix = " and ".join(part for part in (f"`export {exports}`" if exports else "",
                                         f"`unset {' '.join(extra)}`" if extra else "") if part)
    raise ValueError(f"the locale differs from the one this session was hunted under ({detail}); another locale "
                     f"can mean different work, so the comparison would not be like for like. Run {fix} first, "
                     "or start a new hunt.")


def _load_validated_session(sdir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    session_path = sdir / "session.json"
    history_path = sdir / "history.json"
    if not session_path.is_file():
        raise ValueError(f"not a cpu-xray hunt session (missing session.json): {sdir}")
    try:
        session = json.loads(session_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"corrupt hunt session JSON in {sdir}: {exc}") from exc
    if not isinstance(session, dict) or session.get("version") not in SUPPORTED_SESSION_VERSIONS:
        raise ValueError(f"unsupported or corrupt hunt session version in {session_path}")
    session.setdefault("stdin", None)
    session.setdefault("batch", 1)
    session.setdefault("cases", [])
    session.setdefault("hunt_saw_pmu", (session.get("baseline") or {}).get("pmu_ok") is True)
    if type(session["batch"]) is not int or session["batch"] < 1:
        raise ValueError(f"session.json batch must be a positive integer: {session_path}")
    if not isinstance(history, list):
        raise ValueError(f"corrupt history.json in {sdir}")
    for req in ("cwd", "executable", "frozen_baseline", "frozen_baseline_sha256",
                "baseline_argv", "candidate_argv", "baseline"):
        if req not in session:
            raise ValueError(f"session.json missing required field {req!r}")
    return session, history


def _verify_contained_binary(path: Path, expected_parent: Path, expected_sha: str, label: str) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        raise ValueError(f"{label} binary is missing: {path}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ValueError(f"{label} binary must be a regular non-symlink file: {path}")
    resolved_parent = expected_parent.resolve()
    if path.resolve().parent != resolved_parent:
        raise ValueError(f"{label} binary escapes session directory: {path}")
    if _sha256(path) != expected_sha:
        raise ValueError(f"{label} binary SHA-256 changed since recording: {path}")


def _safe_revert_repo(
    git_root: Path,
    session_dir: Path,
    session: dict[str, Any],
    *,
    expected_git_state: dict[str, str] | None = None,
    candidate_patch: Path,
    patch_sha: str,
) -> tuple[bool, str]:
    """Restore tracked repo files to the last promoted state without discarding concurrent edits."""
    if not session.get("is_git_repo") or not session.get("git_clean_at_start"):
        return False, "revert skipped: repository had modified tracked files when `hunt` started"
    git = shutil.which("git")
    if not git:
        return False, "revert skipped: git not found"
    hd = _exec_runner([git, "--no-optional-locks", "rev-parse", "HEAD"], 15, cwd=git_root)
    if hd.returncode != 0 or hd.stdout.strip() != session.get("git_head_at_start"):
        return False, "revert skipped: git HEAD changed since `hunt` started"

    if expected_git_state is None:
        return False, "revert skipped: pre-iteration git tracked state snapshot was unavailable"
    # A single diff against HEAD cannot preserve a distinct intermediate
    # version staged in the index as well as the working-tree contents.
    status = _exec_runner([git, "status", "--porcelain=v1", "-z", "--untracked-files=no"], 15,
                          cwd=git_root, text=False)
    rows_z = status.stdout.split(b"\0")
    has_mixed_index_worktree = False
    ri = 0
    while ri < len(rows_z):
        row = rows_z[ri]
        ri += 1
        if not row:
            continue
        xy = row[:2]
        if len(xy) == 2 and b" " not in xy and b"?" not in xy and b"!" not in xy:
            has_mixed_index_worktree = True
            break
        if xy[:1] in (b"R", b"C") or xy[1:2] in (b"R", b"C"):
            ri += 1  # skip second NUL-delimited orig_path for rename/copy in porcelain=v1 -z
    if status.returncode or has_mixed_index_worktree:
        return False, "revert skipped: cannot safely preserve mixed staged and unstaged changes"
    current_state = _capture_git_tracked_state(git_root)
    if current_state is None or current_state != expected_git_state:
        return (
            False,
            "revert skipped: tracked working-tree or index state drifted during iteration "
            "(concurrent staged or unstaged edit detected; use an isolated `git worktree` for concurrent work)",
        )

    ad = _exec_runner(
        [git, "--no-optional-locks", "diff", "--name-only", "--no-renames", "--diff-filter=A", "-z", "HEAD"],
        15,
        cwd=git_root,
    )
    if ad.returncode != 0:
        return False, f"revert skipped: git diff added-file check failed: {ad.stderr.strip()[-200:]}"
    added_since_head = [p for p in ad.stdout.split("\0") if p]

    promoted_patch = session_dir / "best" / "promoted.patch"
    has_promoted_patch = promoted_patch.is_file() and not promoted_patch.is_symlink() and promoted_patch.stat().st_size > 0
    incumbent_patch_sha = session.get("incumbent_patch_sha256")
    if incumbent_patch_sha and (not has_promoted_patch or _sha256(promoted_patch) != incumbent_patch_sha):
        return False, "revert skipped: promoted.patch missing or modified"
    if has_promoted_patch and not incumbent_patch_sha:
        return False, "revert skipped: unrecorded promoted.patch"
    promoted_added_files: list[str] = []
    incumbent_changed_set = set(session.get("incumbent_changed_files") or [])
    # Preflight the full restoration in a temporary git index BEFORE resetting or checking out any tracked files.
    with tempfile.TemporaryDirectory(prefix="cpu-xray-revert-preflight-") as tmp_idx_dir:
        tmp_index = Path(tmp_idx_dir) / "index"
        idx_env = {**os.environ, "GIT_INDEX_FILE": str(tmp_index)}
        rt = _exec_runner([git, "read-tree", "HEAD"], 30, cwd=git_root, env=idx_env)
        if rt.returncode != 0:
            return False, f"revert skipped: git read-tree preflight failed: {rt.stderr.strip()[-200:]}"
        if has_promoted_patch:
            chk = _exec_runner([git, "apply", "--cached", str(promoted_patch)], 30, cwd=git_root, env=idx_env)
            if chk.returncode != 0:
                return False, f"revert skipped: promoted.patch failed preflight apply check: {chk.stderr.strip()[-200:]}"
            pa = _exec_runner(
                [git, "diff", "--cached", "--name-only", "--no-renames", "--diff-filter=A", "-z", "HEAD"],
                15,
                cwd=git_root,
                env=idx_env,
            )
            if pa.returncode != 0:
                return False, f"revert skipped: preflight added-file query failed: {pa.stderr.strip()[-200:]}"
            promoted_added_files = [p for p in pa.stdout.split("\0") if p]
            for rel in promoted_added_files:
                if rel not in set(added_since_head) and os.path.lexists(git_root / rel):
                    cand_p = git_root / rel
                    if rel in incumbent_changed_set and cand_p.is_file() and not cand_p.is_symlink():
                        continue
                    return False, f"revert skipped: untracked path `{rel}` collides with promoted.patch"
        for rel in set(added_since_head) | set(promoted_added_files):
            cand_p = git_root / rel
            if os.path.lexists(cand_p):
                try:
                    if stat.S_ISDIR(os.lstat(cand_p).st_mode):
                        return False, f"revert skipped: directory at `{rel}` blocks added-file cleanup"
                except OSError as exc:
                    return False, f"revert skipped: cannot stat `{rel}`: {exc}"

    try:
        _validate_candidate_patch(git_root, candidate_patch, patch_sha)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return False, f"revert skipped: {exc}"
    # Reset both staged index and tracked working-tree edits back to initial HEAD, then apply verified promoted.patch.
    rs = _exec_runner([git, "reset", "--quiet", "HEAD"], 30, cwd=git_root)
    if rs.returncode != 0:
        return False, f"git reset failed: {rs.stderr.strip()[-200:]}"
    co = _exec_runner([git, "checkout", "--", "."], 30, cwd=git_root)
    if co.returncode != 0:
        return False, f"git checkout failed: {co.stderr.strip()[-200:]}"
    for rel in set(added_since_head) | (set(promoted_added_files) & incumbent_changed_set):
        target_p = git_root / rel
        try:
            st_p = os.lstat(target_p)
            if stat.S_ISREG(st_p.st_mode) or stat.S_ISLNK(st_p.st_mode):
                target_p.unlink()
        except FileNotFoundError:
            pass

    if has_promoted_patch:
        ap = _exec_runner([git, "apply", str(promoted_patch)], 30, cwd=git_root)
        if ap.returncode != 0:
            return False, f"git apply of promoted patch failed: {ap.stderr.strip()[-200:]}"
        if promoted_added_files:
            ga = _exec_runner([git, "add", "--", *promoted_added_files], 30, cwd=git_root)
            if ga.returncode != 0:
                return False, f"git add of promoted added files failed: {ga.stderr.strip()[-200:]}"
    return True, "reverted"


def _next_iteration_number(sdir: Path, history: list[dict[str, Any]]) -> int:
    highest = len(history)
    iters_root = sdir / "iterations"
    if iters_root.is_dir():
        for child in iters_root.iterdir():
            m = re.fullmatch(r"iter_(\d+)", child.name)
            if m:
                highest = max(highest, int(m.group(1)))
    return highest + 1


DEFAULT_ABBA_ROUNDS = 6
HELD_OUT_HINT = (
    "Choose `--held-out` inputs that take the slow path: inputs the shortcut cannot decide, small or "
    "cache-resident inputs, other options or locales. In field trials a 1.10x sort change was 0.93x on lines "
    "sharing an 8-byte prefix, and a 1.12x jq allocator change was 0.93x on a numeric loop."
)
HELD_OUT_ADVICE = ("This gain is measured on the tuning input only, and a fast path costs something where it "
                   "misses: run `confirm` before shipping. " + HELD_OUT_HINT)


def _resolve_rounds(rounds: int | None, evidence: str) -> int:
    """Default ABBA rounds for an evidence tier; CPU-time evidence needs CPU_TIME_TIER_MIN_ROUNDS."""
    floor = CPU_TIME_TIER_MIN_ROUNDS if evidence == "cpu-time" else 1
    if rounds is None:
        return max(DEFAULT_ABBA_ROUNDS, floor)
    if rounds < floor:
        raise ValueError(f"--evidence cpu-time needs --rounds >= {floor} (got {rounds}); "
                         "with fewer rounds the CPU-time gate can never pass")
    return rounds


def iterate_session(
    session_dir: str | Path,
    *,
    hypothesis: str = "",
    build_cmd: str | None = None,
    verify_cmd: str | None = None,
    rounds: int | None = None,
    control: bool = True,
    against: str = "incumbent",
    wait_quiet_seconds: float = 0.0,
    pin_cpu: int | str | list[int] | None = None,
    allow_different_output: bool = False,
    allow_unchanged_binary: bool = False,
    revert_on_reject: bool = False,
    promote: bool = False,
    tolerance: dict[str, Any] | None = None,
    allow_build_change: bool = False,
    timeout_seconds: float = 60.0,
    evidence: str = "hardware",
    max_rounds: int | None = None,
    simulate: str = "auto",
    verify_cases: bool | None = None,
    file_access_check: bool = True,
    allow_file_access: list[str] | None = None,
    canary_cmd: str | None = None,
) -> dict[str, Any]:
    """Build, verify parity, run hardware ABBA, record durable history, and emit Turn-2 brief.

    `evidence="cpu-time"` additionally allows acceptance on CPU time for hosts
    without a hardware PMU (`cpu_time_tier_gate`); such rows are
    `ACCEPTED_CPU_TIME` with `accepted_tier="cpu_time"`, never `accepted: true`.
    """
    if evidence not in EVIDENCE_TIERS:
        raise ValueError(f"evidence must be one of {', '.join(EVIDENCE_TIERS)}")
    if simulate not in SIMULATE_MODES:
        raise ValueError(f"simulate must be one of {', '.join(SIMULATE_MODES)}")
    rounds = _resolve_rounds(rounds, evidence)
    if max_rounds is not None and max_rounds < rounds:
        raise ValueError("--max-rounds must be >= --rounds")
    if against not in ("incumbent", "baseline"):
        raise ValueError("against must be 'incumbent' or 'baseline'")
    if promote and against != "incumbent":
        raise ValueError("--promote requires comparing against 'incumbent' so regressions cannot replace best/")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    if not math.isfinite(wait_quiet_seconds) or wait_quiet_seconds < 0:
        raise ValueError("wait_quiet_seconds must be finite and nonnegative")
    norm_pin = normalize_cpu_list(pin_cpu)

    sdir = Path(session_dir).resolve(strict=True)
    lock_path = sdir / ".lock"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            return _iterate_session_locked(
                sdir,
                hypothesis=hypothesis,
                build_cmd=build_cmd,
                verify_cmd=verify_cmd,
                rounds=rounds,
                control=control,
                against=against,
                wait_quiet_seconds=wait_quiet_seconds,
                pin_cpu=norm_pin,
                allow_different_output=allow_different_output,
                allow_unchanged_binary=allow_unchanged_binary,
                revert_on_reject=revert_on_reject,
                promote=promote,
                tolerance=tolerance,
                allow_build_change=allow_build_change,
                timeout_seconds=timeout_seconds,
                evidence=evidence,
                max_rounds=max_rounds,
                simulate=simulate,
                verify_cases=verify_cases,
                file_access_check=file_access_check,
                allow_file_access=allow_file_access,
                canary_cmd=canary_cmd,
            )
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _iterate_session_locked(
    sdir: Path,
    *,
    hypothesis: str,
    build_cmd: str | None,
    verify_cmd: str | None,
    rounds: int,
    control: bool,
    against: str,
    wait_quiet_seconds: float,
    pin_cpu: str | None,
    allow_different_output: bool,
    allow_unchanged_binary: bool,
    revert_on_reject: bool,
    promote: bool,
    tolerance: dict[str, Any] | None,
    allow_build_change: bool,
    timeout_seconds: float,
    evidence: str = "hardware",
    max_rounds: int | None = None,
    simulate: str = "auto",
    verify_cases: bool | None = None,
    file_access_check: bool = True,
    allow_file_access: list[str] | None = None,
    canary_cmd: str | None = None,
) -> dict[str, Any]:
    session_path = sdir / "session.json"
    history_path = sdir / "history.json"
    session, history = _load_validated_session(sdir)
    _check_workload_env(session)
    stdin_path = _session_stdin(session, sdir)
    batch = session["batch"]

    frozen_exe = Path(session["frozen_baseline"])
    _verify_contained_binary(frozen_exe, sdir / "baseline", session["frozen_baseline_sha256"], "frozen baseline")
    if session["baseline_argv"][0] != str(frozen_exe):
        raise ValueError("session.json baseline_argv[0] does not match frozen_baseline")

    incumbent_iter = int(session.get("incumbent_iteration", 0))
    incumbent_exe = Path(session.get("incumbent_binary") or session["frozen_baseline"])
    incumbent_sha = str(session.get("incumbent_sha256") or session["frozen_baseline_sha256"])
    incumbent_parent = (sdir / "best") if incumbent_iter > 0 else (sdir / "baseline")
    _verify_contained_binary(incumbent_exe, incumbent_parent, incumbent_sha, "incumbent")

    work_cwd = Path(session["cwd"]).resolve(strict=True)
    repo = Path(session["repo"]).resolve(strict=True) if session.get("repo") else None
    git_root = Path(session["git_root"]).resolve(strict=True) if session.get("git_root") else None
    exe_path = Path(session["executable"])

    effective_build = build_cmd if build_cmd is not None else session.get("build_cmd")
    effective_verify = verify_cmd if verify_cmd is not None else session.get("verify_cmd")
    if effective_build is not None and not effective_build.strip():
        raise ValueError("--build command must not be empty")
    if effective_verify is not None and not effective_verify.strip():
        raise ValueError("--verify command must not be empty")
    if allow_different_output and not effective_verify:
        raise ValueError("--allow-different-output requires a --verify command as correctness oracle")
    tol = normalize_tolerance(tolerance)
    if tol is not None and allow_different_output:
        raise ValueError("--tolerance and --allow-different-output are mutually exclusive")
    correctness_mode = (
        "semantic_verify" if allow_different_output
        else ("typed_tolerance" if tol is not None else "byte_exact")
    )
    effective_verify_cases = bool(effective_verify) if verify_cases is None else bool(verify_cases)
    effective_build_sha = _sha256_text(effective_build) if effective_build else None
    reference_build_sha = session.get("build_cmd_sha256")
    if against == "incumbent" and incumbent_iter > 0:
        # Compare against the binary this iteration is measured against, not only the
        # original baseline: an earlier allowed recipe change must not become invisible.
        reference_build_sha = session.get("incumbent_build_cmd_sha256") or reference_build_sha
    build_recipe_changed = (
        None if reference_build_sha is None else (effective_build_sha != reference_build_sha)
    )
    if promote and build_recipe_changed and not allow_build_change:
        raise ValueError(
            "--promote requires --allow-build-change when the build command differs from the session baseline"
        )

    clean_outputs = [Path(p) for p in session.get("clean_outputs", [])]
    for cp in clean_outputs:
        _assert_not_symlink_path(cp, label="clean_outputs entry")

    compare_argv = (
        [str(incumbent_exe), *session["baseline_argv"][1:]]
        if (against == "incumbent" and incumbent_iter > 0)
        else list(session["baseline_argv"])
    )
    compared_label = "incumbent" if (against == "incumbent" and incumbent_iter > 0) else "baseline"

    iter_num = _next_iteration_number(sdir, history)
    iter_dir = sdir / "iterations" / f"iter_{iter_num:04d}"
    iter_dir.mkdir(parents=True, exist_ok=False)

    recorded_git_state = _capture_git_tracked_state(git_root)
    current_git_head = (recorded_git_state or {}).get("head") or _git_head_sha(git_root)
    patch_bytes, changed_files, cur_untracked = _git_diff_vs_head(git_root)
    init_untracked_set = set(session.get("initial_untracked") or [])
    new_untracked = sorted(u for u in cur_untracked if u not in init_untracked_set)
    patch_path = iter_dir / "candidate.patch"
    _write_bytes_atomic(patch_path, patch_bytes)
    patch_sha = _sha256(patch_path)
    tolerance_evidence: dict[str, Any] | None = None
    case_summary: dict[str, Any] | None = None
    verify_records: list[dict[str, Any]] = []
    file_access_result: dict[str, Any] | None = None

    def finish(
        *,
        ok: bool,
        verdict: str,
        build_ok: bool,
        build_ms: float,
        parity_ok: bool,
        error: str | None = None,
        abba: ABBAResult | None = None,
        cand_sha: str | None = None,
        accepted_tier: str | None = None,
        tier_gate: dict[str, Any] | None = None,
        simulation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        unverified_oracle_cases = [r for r in verify_records if not r.get("verified")]
        if ok and (allow_different_output or effective_verify) and unverified_oracle_cases:
            ok = False
            parity_ok = False
            verdict = "UNVERIFIED_CASES"
            error = (
                f"--verify oracle left {len(unverified_oracle_cases)} recorded case(s) unverified "
                "(--no-verify-cases); enable case verification before accepting or promoting"
            )
        if ok and accepted_tier is None:
            accepted_tier = "hardware"
        reverted = False
        revert_note = ""
        promoted = False
        if not ok and revert_on_reject and git_root is not None:
            reverted, revert_note = _safe_revert_repo(
                git_root, sdir, session, expected_git_state=recorded_git_state,
                candidate_patch=patch_path, patch_sha=patch_sha,
            )
            if reverted and exe_path.is_file() and not exe_path.is_symlink():
                try:
                    if _sha256(exe_path) != incumbent_sha:
                        _copy_file_atomic(incumbent_exe, exe_path)
                except OSError:
                    pass
        if ok and promote:
            if git_root is not None:
                if recorded_git_state is None or recorded_git_state != _capture_git_tracked_state(git_root):
                    raise ValueError("Promotion refused: tracked state changed or unavailable")
                _validate_candidate_patch(git_root, patch_path, patch_sha)
            best_dir = sdir / "best"
            best_dir.mkdir(exist_ok=True)
            best_bin = best_dir / (session.get("invoked_name") or exe_path.name)
            _copy_file_atomic(exe_path, best_bin)
            promoted_patch_path = best_dir / "promoted.patch"
            _write_bytes_atomic(promoted_patch_path, patch_bytes)
            session["best_iteration"] = iter_num
            session["incumbent_iteration"] = iter_num
            session["incumbent_binary"] = str(best_bin)
            session["incumbent_sha256"] = cand_sha or _sha256(best_bin)
            session["incumbent_patch_sha256"] = _sha256(promoted_patch_path)
            session["incumbent_base_commit"] = current_git_head
            session["incumbent_changed_files"] = list(changed_files)
            session["incumbent_build_cmd"] = effective_build
            session["incumbent_build_cmd_sha256"] = effective_build_sha
            session["incumbent_correctness_mode"] = correctness_mode
            session["incumbent_evidence_tier"] = accepted_tier
            _write_json_atomic(session_path, session)
            promoted = True

        coaching = _diagnose_iteration(abba, verdict)
        if tier_gate:
            coaching = [("Advisory bootstrap summary (the gate result follows): " + note)
                        if note.startswith("CPU-time speedup") else note for note in coaching]
        resource_checks = _resource_checks(abba)
        if resource_checks:
            coaching.extend(resource_checks["notes"])
        if tier_gate and not tier_gate.get("passed"):
            coaching.append("CPU-time gate not met: " + "; ".join(tier_gate.get("reasons") or []) + ".")
        elif ok and tier_gate and tier_gate.get("passed"):
            coaching.append(
                f"Accepted on CPU time (weaker than hardware evidence): CPU-time lower bound "
                f"{tier_gate['cpu_time']['lower']:.4f} >= required {tier_gate['required_lower_bound']:.4f}; "
                f"wall lower bound {tier_gate['wall']['lower']:.4f}. Run `confirm --evidence cpu-time` before shipping."
            )
        if ok:
            if not promote:
                coaching.append("Incumbent unchanged. Future comparisons still use the same reference until --promote.")
            coaching.append(HELD_OUT_ADVICE)
        if ok and build_recipe_changed:
            coaching.append(
                "Build command differs from the session baseline; the win is confounded by the recipe change "
                "(allowed via --allow-build-change)."
            )
        if revert_note and not reverted:
            coaching.append(revert_note)
        if new_untracked and reverted:
            coaching.append(
                "Note: new untracked files remain in repo (never auto-deleted): "
                + ", ".join(new_untracked[:5])
            )
        row: dict[str, Any] = {
            "iter": iter_num,
            "hypothesis": hypothesis,
            "compared_against": compared_label,
            "incumbent_iteration_before": incumbent_iter,
            "changed_files": changed_files,
            "new_untracked_files": new_untracked,
            "base_commit": current_git_head,
            "patch_sha256": patch_sha,
            "candidate_sha256": cand_sha,
            "build_ok": build_ok,
            "build_ms": round(build_ms, 1),
            "build_cmd": effective_build,
            "build_cmd_sha256": effective_build_sha,
            "build_recipe_changed": build_recipe_changed,
            "correctness_mode": correctness_mode,
            "tolerance": tol,
            "tolerance_evidence": tolerance_evidence,
            "parity_ok": parity_ok,
            "verdict": verdict,
            # `accepted` stays hardware-only for existing consumers; see accepted_tier.
            "accepted": bool(ok and accepted_tier == "hardware"),
            "accepted_tier": accepted_tier if ok else None,
            "evidence": evidence,
            "cpu_time_gate": tier_gate,
            "batch": batch,
            "stdin_sha256": (session.get("stdin") or {}).get("sha256"),
            "control_enabled": control,
            "rounds": rounds,
            "wall_speedup": abba.wall_speedup if (abba and abba.ok) else None,
            "cycle_reduction_ratio": abba.cycle_reduction_ratio if (abba and abba.ok and abba.pmu_ok) else None,
            "instruction_ratio": abba.instruction_ratio_cand_over_base if (abba and abba.ok and abba.pmu_ok) else None,
            "baseline_ipc": abba.baseline_ipc if (abba and abba.ok and abba.pmu_ok) else None,
            "candidate_ipc": abba.candidate_ipc if (abba and abba.ok and abba.pmu_ok) else None,
            "noise_cv_pct": abba.noise_cv_pct if (abba and abba.ok) else None,
            "cpu_time_speedup": (abba.cpu_time_evidence or {}).get("cpu_time_speedup") if (abba and abba.ok) else None,
            "cpu_time_interval": (abba.cpu_time_evidence or {}).get("speedup_95pct_interval") if (abba and abba.ok) else None,
            "cpu_time_verdict": (abba.cpu_time_evidence or {}).get("verdict") if (abba and abba.ok) else None,
            "min_pcore_share": abba.min_pcore_share if (abba and abba.ok) else None,
            "reverted": reverted,
            "promoted": promoted,
            "error": error,
            "coaching": coaching,
            "abba": abba.to_dict() if abba else None,
            "simulation": simulation,
            "resource_checks": resource_checks,
            "cases": case_summary,
            "verification": {
                "mode": correctness_mode,
                "verify_cmd_configured": bool(effective_verify),
                "expected_cases": (
                    (1 if session["baseline"]["exit_code"] == 0 else 0)
                    + sum(1 for c in (session.get("cases") or []) if c.get("exit_code") == 0)
                ),
                "all_cases_covered": (
                    len(verify_records)
                    >= (
                        (1 if session["baseline"]["exit_code"] == 0 else 0)
                        + sum(1 for c in (session.get("cases") or []) if c.get("exit_code") == 0)
                    )
                    and bool(verify_records)
                    and all(
                        r.get("verified") is True and r.get("passed") is True for r in verify_records
                    )
                ),
                "cases": verify_records,
            } if (effective_verify or allow_different_output) else None,
            "file_access": file_access_result,
            "iter_dir": str(iter_dir),
        }
        history_entry = {k: v for k, v in row.items() if k != "abba"}
        history.append(history_entry)
        _write_json_atomic(history_path, history)
        brief_text = _render_turn2_brief(session, row, history)
        _write_text_atomic(iter_dir / "turn2_brief.md", brief_text)
        _write_json_atomic(iter_dir / "result.json", row)
        row["brief_path"] = str(iter_dir / "turn2_brief.md")
        return row

    # Compare against the prior iteration, since a user may already have built this candidate.
    build_ms = 0.0
    if effective_build:
        # Guard 1-second mtime build tools (e.g. macOS /usr/bin/make GNU Make 3.81) when back-to-back
        # iterations edit tracked/untracked source files inside the same wall-clock integer second.
        if git_root is not None and (changed_files or new_untracked):
            prev_build_sec = int(exe_path.stat().st_mtime) if exe_path.is_file() else 0
            if iter_num > 1:
                prev_log = sdir / "iterations" / f"iter_{iter_num - 1:04d}" / "build.log"
                if prev_log.is_file():
                    prev_build_sec = max(prev_build_sec, int(prev_log.stat().st_mtime))
            if prev_build_sec > 0:
                same_sec_paths: list[Path] = []
                for rel in (*changed_files, *new_untracked):
                    cand_p = git_root / rel
                    try:
                        st_p = os.lstat(cand_p)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(st_p.st_mode) and int(st_p.st_mtime) <= prev_build_sec:
                        same_sec_paths.append(cand_p)
                if same_sec_paths:
                    wait_for = (prev_build_sec + 1.01) - time.time()
                    if 0.0 < wait_for <= 1.1:
                        time.sleep(wait_for)
                    for cand_p in same_sec_paths:
                        try:
                            os.utime(cand_p, None)
                        except OSError:
                            pass
        build_cwd = repo or work_cwd
        t0 = time.monotonic()
        try:
            b_proc = _run_shell_cmd(effective_build, max(timeout_seconds, 180.0), cwd=build_cwd)
        except subprocess.TimeoutExpired:
            build_ms = (time.monotonic() - t0) * 1000.0
            return finish(
                ok=False, verdict="BUILD_TIMEOUT", build_ok=False, build_ms=build_ms,
                parity_ok=False, error=f"build command timed out: {effective_build}",
            )
        except OSError as exc:
            build_ms = (time.monotonic() - t0) * 1000.0
            return finish(
                ok=False, verdict="BUILD_FAILED", build_ok=False, build_ms=build_ms,
                parity_ok=False, error=str(exc),
            )
        build_ms = (time.monotonic() - t0) * 1000.0
        _write_text_atomic(iter_dir / "build.log", (b_proc.stdout or "") + "\n" + (b_proc.stderr or ""))
        if b_proc.returncode != 0:
            tail = ((b_proc.stderr or "") + "\n" + (b_proc.stdout or "")).strip()[-600:]
            return finish(
                ok=False, verdict="BUILD_FAILED", build_ok=False, build_ms=build_ms,
                parity_ok=False, error=f"build failed (exit={b_proc.returncode}): {tail}",
            )

    if not exe_path.is_file():
        return finish(
            ok=False, verdict="BUILD_FAILED", build_ok=False, build_ms=build_ms,
            parity_ok=False, error=f"candidate binary missing after build: {exe_path}",
        )
    cand_sha = _sha256(exe_path)
    last_patch_sha = history[-1].get("patch_sha256") if history else None
    compare_target_sha = incumbent_sha if compared_label == "incumbent" else session["frozen_baseline_sha256"]
    if not allow_unchanged_binary:
        if cand_sha == compare_target_sha:
            reason = (
                "no build command configured; rebuild manually or pass --build"
                if effective_build is None
                else f"candidate binary SHA-256 is identical to {compared_label} (edit had no effect or wrong --build target)"
            )
            return finish(
                ok=False, verdict="NOOP_BUILD", build_ok=True, build_ms=build_ms,
                parity_ok=False, error=reason, cand_sha=cand_sha,
            )
        if (
            effective_build is not None
            and history
            and cand_sha == history[-1].get("candidate_sha256")
            and last_patch_sha is not None
            and patch_sha != last_patch_sha
        ):
            return finish(
                ok=False, verdict="NOOP_BUILD", build_ok=True, build_ms=build_ms, parity_ok=False,
                error="source diff changed since last iteration, but build left executable SHA-256 unchanged (stale build / missing dependency)",
                cand_sha=cand_sha,
            )

    # 2. Correctness & parity check BEFORE ABBA timing.
    base_stdout_bytes: bytes | None = None
    if tol is not None and not allow_different_output:
        base_stdout_path = iter_dir / "base_stdout.bin"
        try:
            base_sample = exec_with_counters(
                session["baseline_argv"], label="base_parity", cwd=work_cwd,
                stdout_path=base_stdout_path, timeout_s=timeout_seconds, clean_outputs=clean_outputs,
                stdin_path=stdin_path,
            )
            if base_sample.timed_out or base_sample.exit_code != session["baseline"]["exit_code"]:
                return finish(
                    ok=False, verdict="PARITY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                    error=(
                        "frozen baseline re-run failed under typed tolerance "
                        f"(exit={base_sample.exit_code}, timed_out={base_sample.timed_out})"
                    ),
                    cand_sha=cand_sha,
                )
            base_stdout_bytes = _read_stdout_for_tolerance(base_stdout_path)
        finally:
            base_stdout_path.unlink(missing_ok=True)

    cand_stdout = iter_dir / "cand_stdout.bin"
    iter_cands, _, _ = _candidate_output_paths(session["candidate_argv"], work_cwd, None)
    iter_explicit = set(clean_outputs)
    iter_pre = _snapshot_paths(iter_cands)
    try:
        with _ProtectedInputs(iter_cands, iter_explicit) as iter_guard:
            cand_sample = exec_with_counters(
                session["candidate_argv"], label="cand_parity", cwd=work_cwd,
                stdout_path=cand_stdout, timeout_s=timeout_seconds, clean_outputs=clean_outputs,
                stdin_path=stdin_path,
            )
            iter_post = _snapshot_paths(iter_cands)
            for p_in in iter_cands:
                if iter_pre[p_in][0] and p_in not in iter_explicit:
                    if (
                        not iter_post[p_in][0]
                        or iter_pre[p_in][1:4] != iter_post[p_in][1:4]
                        or iter_guard.changed_content(p_in)
                    ):
                        iter_guard.restore_all()
                        return finish(
                            ok=False,
                            verdict="PARITY_FAILED",
                            build_ok=True,
                            build_ms=build_ms,
                            parity_ok=False,
                            error=(
                                f"candidate deleted or modified pre-existing input file: {p_in} "
                                "(restored from staging backup)"
                            ),
                            cand_sha=cand_sha,
                        )
        if cand_sample.timed_out or cand_sample.exit_code != session["baseline"]["exit_code"]:
            return finish(
                ok=False, verdict="PARITY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                error=(
                    f"candidate failed workload (exit={cand_sample.exit_code}, "
                    f"timed_out={cand_sample.timed_out}): {cand_sample.error or ''}"
                ),
                cand_sha=cand_sha,
            )
        if not allow_different_output:
            if tol is None:
                if _sha256(cand_stdout) != session["baseline"]["stdout_sha256"]:
                    return finish(
                        ok=False, verdict="PARITY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                        error=(
                            "candidate stdout differs from frozen baseline "
                            "(supply --verify + --allow-different-output if non-identical encodings are legal)"
                        ),
                        cand_sha=cand_sha,
                    )
            else:
                comparison = compare_stdout(
                    base_stdout_bytes or b"", _read_stdout_for_tolerance(cand_stdout), tol)
                if not comparison["ok"]:
                    return finish(
                        ok=False, verdict="PARITY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                        error=f"candidate stdout exceeds typed tolerance: {comparison['detail']}",
                        cand_sha=cand_sha,
                    )
                tolerance_evidence = comparison["observed_error"]
            for out_rec in session.get("output_files", []):
                p = Path(out_rec["path"])
                if not p.is_file() or p.is_symlink() or _sha256(p) != out_rec["sha256"]:
                    return finish(
                        ok=False, verdict="PARITY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                        error=f"candidate output file differs from frozen baseline: {out_rec['path']}",
                        cand_sha=cand_sha,
                    )
        if effective_verify:
            v_ok, v_err, v_rec = _run_verify_oracle(
                effective_verify, timeout_s=timeout_seconds, cwd=work_cwd, cand_stdout=cand_stdout,
                case_kind="primary", case_index=0, case_args=shlex.join(session["baseline_argv"][1:]),
                output_files=clean_outputs,
            )
            verify_records.append(v_rec)
            if not v_ok:
                v_verdict = "VERIFY_TIMEOUT" if v_rec.get("timed_out") else "VERIFY_FAILED"
                return finish(
                    ok=False, verdict=v_verdict, build_ok=True, build_ms=build_ms,
                    parity_ok=False, error=v_err, cand_sha=cand_sha,
                )
    finally:
        cand_stdout.unlink(missing_ok=True)

    # 2b. Recorded cases: parity only (not timed).
    if session.get("cases"):
        case_error, case_summary = _check_cases(
            session, cand_exe=session["candidate_argv"][0], work_cwd=work_cwd, stdin_path=stdin_path,
            timeout_s=timeout_seconds, scratch=iter_dir, tol=tol, allow_different_output=allow_different_output,
            verify_cmd=effective_verify, verify_cases=effective_verify_cases,
            verify_records=verify_records)
        _clean_files(clean_outputs)
        if case_error:
            return finish(ok=False, verdict="PARITY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                          error=case_error, cand_sha=cand_sha)
    unverified_iter_cases = [r for r in verify_records if not r.get("verified")]
    if (allow_different_output or effective_verify) and unverified_iter_cases:
        return finish(
            ok=False,
            verdict="UNVERIFIED_CASES",
            build_ok=True,
            build_ms=build_ms,
            parity_ok=False,
            error=(
                f"--verify oracle left {len(unverified_iter_cases)} recorded case(s) unverified "
                "(--no-verify-cases); enable case verification before timing, accepting, or promoting"
            ),
            cand_sha=cand_sha,
        )

    # 2c. Warm-cache guard: the candidate must not touch files the baseline does not.
    if file_access_check:
        file_access_result = check_file_access(
            compare_argv, session["candidate_argv"], cwd=work_cwd, stdin_path=stdin_path,
            timeout_s=timeout_seconds * 5, clean=lambda: _clean_files(clean_outputs), allow=allow_file_access,
            since=_session_started(session))
        if file_access_result["findings"]:
            return finish(
                ok=False, verdict="UNTRACKED_FILE_ACCESS", build_ok=True, build_ms=build_ms, parity_ok=True,
                error=("candidate touches files the baseline does not (a disk cache makes timed runs warm): "
                       + describe_findings(file_access_result["findings"])
                       + ". If intended, pass --allow-file-access GLOB."),
                cand_sha=cand_sha)
    else:
        file_access_result = {"available": False, "findings": [], "reason": "disabled (--no-file-access-check)"}

    effective_canary = canary_cmd if canary_cmd is not None else session.get("canary_cmd")
    if effective_canary and effective_canary.strip():
        canary_env = dict(os.environ)
        canary_env["CPU_XRAY_BASELINE_BIN"] = str(frozen_exe)
        canary_env["CPU_XRAY_INCUMBENT_BIN"] = str(incumbent_exe)
        canary_env["CPU_XRAY_CANDIDATE_BIN"] = str(exe_path)
        try:
            c_proc = subprocess.run(
                ["/bin/sh", "-c", effective_canary],
                cwd=str(work_cwd),
                env=canary_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return finish(
                ok=False, verdict="CANARY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                error=f"Pre-ABBA adversarial canary timed out after {timeout_seconds:g}s",
                cand_sha=cand_sha,
            )
        if c_proc.returncode != 0:
            c_tail = ((c_proc.stderr or "") + "\n" + (c_proc.stdout or "")).strip()[-800:]
            return finish(
                ok=False, verdict="CANARY_FAILED", build_ok=True, build_ms=build_ms, parity_ok=False,
                error=f"Pre-ABBA adversarial canary exited {c_proc.returncode}: {c_tail}",
                cand_sha=cand_sha,
            )

    # 3. Palindromic hardware-counter ABBA directly on incumbent/baseline vs rebuilt candidate.
    expected_iter_files = (
        ({rec["path"]: rec["sha256"] for rec in session.get("output_files", [])} or None)
        if not allow_different_output else None
    )
    try:
        abba = run_abba_comparison(
            compare_argv, session["candidate_argv"],
            rounds=rounds, cwd=work_cwd, fixed_work=True,
            control=control, wait_quiet_s=wait_quiet_seconds, pin_cpu=pin_cpu,
            timeout_s=timeout_seconds, clean_outputs=clean_outputs,
            baseline_label=compared_label, candidate_label=f"iter_{iter_num:04d}",
            stdin_path=stdin_path, batch=batch, max_rounds=max_rounds,
            cpu_time_tier=evidence == "cpu-time" and not session.get("hunt_saw_pmu"),
            expected_stdout_sha256=(session["baseline"]["stdout_sha256"]
                                    if tol is None and not allow_different_output else None),
            expected_output_files=expected_iter_files,
        )
    finally:
        _clean_files(clean_outputs)
    try:
        _session_stdin(session, sdir)
    except ValueError as exc:
        return finish(ok=False, verdict="INPUT_CHANGED", build_ok=True, build_ms=build_ms, parity_ok=True,
                      error=f"frozen stdin changed during measurement: {exc}", abba=abba, cand_sha=cand_sha)

    simulation: dict[str, Any] | None = None
    try:
        simulation = _iteration_simulation(
            simulate, abba=abba, session=session, sdir=sdir, compare_argv=compare_argv,
            cand_argv=list(session["candidate_argv"]), cwd=work_cwd, stdin_path=stdin_path,
            clean_outputs=clean_outputs, batch=batch)
    except (OSError, ValueError) as exc:
        simulation = {"mode": simulate, "ran": False, "skipped_reason": f"simulation error: {exc}"}
    try:
        _session_stdin(session, sdir)
    except ValueError as exc:
        return finish(ok=False, verdict="INPUT_CHANGED", build_ok=True, build_ms=build_ms, parity_ok=True,
                      error=f"frozen stdin changed during simulation: {exc}", abba=abba, cand_sha=cand_sha)

    tier_gate: dict[str, Any] | None = None
    base_accept = accepts_optimization(abba, parity_passed=True)
    if base_accept:
        if control and rounds >= 5:
            if uncertainty_supports_gain(abba):
                accepted, verdict = True, "ACCEPTED"
            else:
                accepted, verdict = False, "REJECTED_UNCERTAINTY"
        else:
            accepted, verdict = False, "SCREENED_FASTER_UNCONFIRMED"
    elif not abba.ok:
        accepted, verdict = False, abba.verdict
    elif evidence == "cpu-time" and not abba.pmu_ok:
        tier_gate = cpu_time_tier_gate(abba, hunt_saw_pmu=bool(session.get("hunt_saw_pmu")))
        if not control:
            tier_gate["passed"] = False
            tier_gate["reasons"].append("A/A controls are disabled (--no-control)")
        if tier_gate["passed"]:
            accepted, verdict = True, "ACCEPTED_CPU_TIME"
        else:
            accepted, verdict = False, "REJECTED_CPU_TIME_GATE"
    else:
        accepted, verdict = False, f"REJECTED_{abba.verdict}"

    return finish(
        ok=accepted, verdict=verdict, build_ok=True, build_ms=build_ms,
        parity_ok=True, error=None if abba.ok else "; ".join(abba.warnings) or abba.verdict,
        abba=abba, cand_sha=cand_sha,
        accepted_tier=("cpu_time" if verdict == "ACCEPTED_CPU_TIME" else "hardware") if accepted else None,
        tier_gate=tier_gate,
        simulation=simulation,
    )


def _abba_rss_energy(abba: ABBAResult) -> dict[str, float | None]:
    """Summarize median baseline/candidate peak RSS (MiB) and energy (mJ) from ABBA samples."""
    import statistics

    base_s = [s for s in abba.samples if s.label == abba.baseline_label]
    cand_s = [s for s in abba.samples if s.label == abba.candidate_label]
    def _med(vals: list[float]) -> float | None:
        return round(statistics.median(vals), 2) if vals else None
    return {
        "baseline_rss_mb": _med([s.peak_rss_mb for s in base_s if s.peak_rss_mb > 0]),
        "candidate_rss_mb": _med([s.peak_rss_mb for s in cand_s if s.peak_rss_mb > 0]),
        "baseline_energy_mj": _med([s.energy_mj for s in base_s if s.energy_mj is not None]),
        "candidate_energy_mj": _med([s.energy_mj for s in cand_s if s.energy_mj is not None]),
    }


def _kind_count(report: dict[str, Any], kind: str) -> str:
    rows = [h for h in report["held_out"] if h.get("kind", "held_out") == kind]
    # A CPU-time gate pass counts only when parity also passed with no parity_error.
    passed = sum(
        1 for h in rows
        if h.get("parity_ok", True) and not h.get("parity_error")
        and (h["passed"] or (h.get("cpu_time_gate") or {}).get("passed"))
    )
    return f"{passed}/{len(rows)}"


def _primary_status(prim: dict[str, Any]) -> str:
    """`passed` records the hardware gate only; name the tier that decided."""
    if prim["passed"]:
        return "passed"
    # A CPU-time gate pass counts only when parity also passed.
    if prim.get("parity_ok") and (prim.get("cpu_time_gate") or {}).get("passed"):
        return "passed on CPU time"
    return "failed"


def _render_confirm_brief(report: dict[str, Any]) -> str:
    prim = report["primary"]
    verdict = report.get("verdict") or ("SHIP_READY" if report["ship_ready"] else "NEEDS_WORK")
    lines: list[str] = [
        f"# CPU X-Ray Candidate Confirmation (`{verdict}`)",
        "",
        f"- **Session:** `{report['session_dir']}`",
        f"- **Frozen baseline:** `{report['baseline_binary']}` (`{report['baseline_sha256'][:12]}`)",
        f"- **Candidate:** `{report['candidate_binary']}` (`{report['candidate_sha256'][:12]}`, source=`{report['candidate_source']}`)",
        f"- **Verdict:** `{verdict}` (primary=`{_primary_status(prim)}`, held-out=`{_kind_count(report, 'held_out')}`, "
        f"recorded cases=`{_kind_count(report, 'recorded')}`, tests=`{report['tests_passed']}/{len(report['tests'])}`)",
        "",
        "## 1. Fresh Cumulative Confirmation vs Frozen Baseline",
        f"- **Parity:** {'PASS' if prim['parity_ok'] else 'FAIL'} "
        f"(`{report.get('correctness_mode', 'byte_exact')}`)",
    ]
    if isinstance(report.get("verification"), dict):
        ver = report["verification"]
        vcases = ver.get("cases") or []
        v_done = sum(1 for r in vcases if isinstance(r, dict) and r.get("verified") is True and r.get("passed") is True)
        v_total = max(len(vcases), int(ver.get("expected_cases") or 0))
        v_status = "PASS" if ver.get("all_cases_covered") else "INCOMPLETE/FAILED"
        lines.append(
            f"- **Verification oracle:** {v_status} (`{v_done}/{v_total}` case(s) verified, mode=`{ver.get('mode')}`)"
        )
    if report.get("tolerance"):
        lines.append(f"- **Tolerance:** `{json.dumps(report['tolerance'], sort_keys=True)}`")
    if report.get("tolerance_evidence"):
        ev = report["tolerance_evidence"]
        lines.append(
            f"- **Observed error:** abs `{ev['abs']:.6g}`, rel `{ev['rel']:.3g}`, ulp `{ev['ulp']}`"
        )
    recipe = report.get("build_recipe") or {}
    if recipe.get("changed") is not None:
        lines.append(
            f"- **Build recipe:** {'CHANGED' if recipe['changed'] else 'unchanged'} "
            f"(baseline `{(recipe.get('baseline_sha256') or 'unknown')[:12]}`, "
            f"candidate `{(recipe.get('candidate_sha256') or 'unknown')[:12]}`, "
            f"allowed=`{recipe.get('change_allowed')}`)"
        )
    if prim.get("error"):
        lines.append(f"- **Failure detail:** {prim['error']}")
    if prim.get("abba") and prim["abba"].get("ok"):
        a = prim["abba"]
        re_stats = prim.get("resource_stats") or {}
        unc = a.get("uncertainty") or {}
        w_ci = unc.get("wall") or {}
        c_ci = unc.get("cycles") or {}
        w_ci_s = f"[{w_ci['lower']:.3f}x, {w_ci['upper']:.3f}x]" if "lower" in w_ci else "n/a"
        c_ci_s = f"[{c_ci['lower']:.3f}x, {c_ci['upper']:.3f}x]" if "lower" in c_ci else "n/a"
        lines.append(
            f"- **Wall:** `{a['wall_speedup']:.4f}x` (`{a['baseline_median_ms']:.2f} ms -> {a['candidate_median_ms']:.2f} ms`, 95% CI {w_ci_s})"
        )
        lines.append(
            f"- **Cycles:** `{a['cycle_reduction_ratio']:.4f}x` (95% CI {c_ci_s}), "
            f"ins `{a['instruction_ratio_cand_over_base']:.4f}x`, IPC `{a['baseline_ipc']:.3f} -> {a['candidate_ipc']:.3f}`"
            if a["cycle_reduction_ratio"] else "- **Cycles:** n/a (no hardware counters)"
        )
        lines.append(
            f"- **Quality:** CV `{a['noise_cv_pct']:.2f}%`, P-core `{a['min_pcore_share']}`, verdict `{a['verdict']}`"
        )
        if re_stats.get("baseline_rss_mb") is not None or re_stats.get("baseline_energy_mj") is not None:
            lines.append(
                f"- **Resources:** peak RSS `{re_stats.get('baseline_rss_mb')} -> {re_stats.get('candidate_rss_mb')} MiB`, "
                f"energy `{re_stats.get('baseline_energy_mj')} -> {re_stats.get('candidate_energy_mj')} mJ`"
            )

    prim_gate = describe_cpu_time_gate(prim.get("cpu_time_gate"))
    if prim_gate:
        lines.append(f"- **CPU-time gate (cumulative):** {prim_gate}")
        if prim["cpu_time_gate"].get("reasons"):
            lines.append("  - Reasons: " + "; ".join(prim["cpu_time_gate"]["reasons"]))

    lines.extend(["", "## 2. Held-Out Workloads (Anti-Overfitting & Non-Regression)"])
    if report["held_out"]:
        lines.append("| # | Kind | Args | Parity | Wall | Cycles | Verdict |")
        lines.append("|---:|---|---|---|---:|---:|---|")
        for idx, ho in enumerate(report["held_out"], start=1):
            w = f"{ho['wall_speedup']:.3f}x" if ho.get("wall_speedup") else "-"
            c = f"{ho['cycle_reduction_ratio']:.3f}x" if ho.get("cycle_reduction_ratio") else "-"
            args_s = shorten_middle(ho["args_str"].replace("|", "/"))
            kind = "recorded case" if ho.get("kind") == "recorded" else "held-out"
            lines.append(f"| {idx} | {kind} | `{args_s}` | {'PASS' if ho['parity_ok'] else 'FAIL'} | {w} | {c} | "
                         f"`{ho['verdict']}` |")
            if ho.get("error"):
                lines.append(f"  - {ho['error'][:300]}")
        if any(ho.get("kind") == "recorded" for ho in report["held_out"]):
            lines.append("- Recorded cases (`hunt --case`) were visible during tuning; they guard against "
                         "regressions but are not held-out evidence.")
        for idx, ho in enumerate(report["held_out"], start=1):
            gate_line = describe_cpu_time_gate(ho.get("cpu_time_gate"))
            if gate_line:
                lines.append(f"- **CPU-time gate, held-out #{idx}:** {gate_line}")
    else:
        lines.append("_None supplied. Pass `--held-out \"<args...>\"` to verify gains generalize beyond the single tuning input._")

    cases = report.get("cases")
    if cases:
        status = f"FAILED: {cases['error']}" if cases.get("error") else f"{cases['checked']}/{cases['total']} passed"
        lines.append(f"- **Recorded case parity ({cases['mode']}):** {status}")
    access = (report["primary"] or {}).get("file_access")
    if access is not None:
        lines.append("- **File access (warm-cache guard):** "
                     + ("checked, no candidate-only paths" if access.get("available") and not access.get("findings")
                        else f"unavailable ({access.get('reason')})" if not access.get("available")
                        else describe_findings(access["findings"])))
    lines.extend(["", "## 3. Unit Tests & Adversarial Edge-Case Checks (`--test-cmd`)"])
    if report["tests"]:
        lines.append("| # | Command | Status | Time |")
        lines.append("|---:|---|---|---:|")
        for idx, tc in enumerate(report["tests"], start=1):
            cmd_s = shorten_middle(tc["command"].replace("|", "/"))
            st_s = "PASS" if tc["passed"] else f"FAIL (exit={tc['exit_code']})"
            lines.append(f"| {idx} | `{cmd_s}` | {st_s} | {tc['wall_ms']:.0f} ms |")
            if not tc["passed"] and tc.get("detail"):
                lines.append(f"  - Failure output: `{tc['detail'][:240]}`")
    else:
        lines.append("_None supplied. Pass `--test-cmd \"<cmd>\"` (with `$CPU_XRAY_BASELINE_BIN` / `$CPU_XRAY_CANDIDATE_BIN`) to vet edge cases and project tests._")

    if report.get("advisories"):
        lines.extend(["", "## Advisories & Scope Limitations"])
        for adv in report["advisories"]:
            lines.append(f"- {adv}")
    return "\n".join(lines) + "\n"


def confirm_session(
    session_dir: str | Path,
    *,
    held_out: list[str] | None = None,
    test_cmds: list[str] | None = None,
    verify_cmd: str | None = None,
    allow_different_output: bool = False,
    rounds: int | None = None,
    control: bool = True,
    min_held_out_ratio: float = 0.98,
    wait_quiet_seconds: float = 0.0,
    pin_cpu: int | str | list[int] | None = None,
    timeout_seconds: float = 60.0,
    use_current_binary: bool = False,
    tolerance: dict[str, Any] | None = None,
    allow_build_change: bool = False,
    evidence: str = "hardware",
    recorded_cases: int = 3,
    verify_cases: bool | None = None,
    file_access_check: bool = True,
    allow_file_access: list[str] | None = None,
) -> dict[str, Any]:
    """Independently vet a discovered candidate before shipping: fresh cumulative ABBA,
    held-out parity/non-regression checks, and differential/unit `--test-cmd` gates."""
    if evidence not in EVIDENCE_TIERS:
        raise ValueError(f"evidence must be one of {', '.join(EVIDENCE_TIERS)}")
    rounds = _resolve_rounds(rounds, evidence)
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    if not math.isfinite(wait_quiet_seconds) or wait_quiet_seconds < 0:
        raise ValueError("wait_quiet_seconds must be finite and nonnegative")
    if not math.isfinite(min_held_out_ratio) or not (0.5 <= min_held_out_ratio <= 1.0):
        raise ValueError("min_held_out_ratio must be in [0.5, 1.0]")
    norm_pin = normalize_cpu_list(pin_cpu)

    sdir = Path(session_dir).resolve(strict=True)
    lock_path = sdir / ".lock"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            return _confirm_session_locked(
                sdir,
                held_out=held_out or [],
                test_cmds=test_cmds or [],
                verify_cmd=verify_cmd,
                allow_different_output=allow_different_output,
                rounds=rounds,
                control=control,
                min_held_out_ratio=min_held_out_ratio,
                wait_quiet_seconds=wait_quiet_seconds,
                pin_cpu=norm_pin,
                timeout_seconds=timeout_seconds,
                use_current_binary=use_current_binary,
                tolerance=tolerance,
                allow_build_change=allow_build_change,
                evidence=evidence,
                recorded_cases=recorded_cases,
                verify_cases=verify_cases,
                file_access_check=file_access_check,
                allow_file_access=allow_file_access,
            )
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def _confirm_session_locked(
    sdir: Path,
    *,
    held_out: list[str],
    test_cmds: list[str],
    verify_cmd: str | None,
    allow_different_output: bool,
    rounds: int,
    control: bool,
    min_held_out_ratio: float,
    wait_quiet_seconds: float,
    pin_cpu: str | None,
    timeout_seconds: float,
    use_current_binary: bool,
    tolerance: dict[str, Any] | None,
    allow_build_change: bool,
    evidence: str = "hardware",
    recorded_cases: int = 3,
    verify_cases: bool | None = None,
    file_access_check: bool = True,
    allow_file_access: list[str] | None = None,
) -> dict[str, Any]:
    if evidence not in EVIDENCE_TIERS:
        raise ValueError(f"evidence must be one of {', '.join(EVIDENCE_TIERS)}")
    session, history = _load_validated_session(sdir)
    _check_workload_env(session)
    stdin_path = _session_stdin(session, sdir)
    batch = session["batch"]
    hunt_saw_pmu = bool(session.get("hunt_saw_pmu"))
    frozen_exe = Path(session["frozen_baseline"])
    _verify_contained_binary(frozen_exe, sdir / "baseline", session["frozen_baseline_sha256"], "frozen baseline")
    if session["baseline_argv"][0] != str(frozen_exe):
        raise ValueError("session.json baseline_argv[0] does not match frozen_baseline")

    work_cwd = Path(session["cwd"]).resolve(strict=True)
    repo = Path(session["repo"]).resolve(strict=True) if session.get("repo") else None
    git_root = Path(session["git_root"]).resolve(strict=True) if session.get("git_root") else None
    effective_verify = verify_cmd if verify_cmd is not None else session.get("verify_cmd")
    if effective_verify is not None and not effective_verify.strip():
        raise ValueError("--verify command must not be empty")
    if allow_different_output and not effective_verify:
        raise ValueError("--allow-different-output requires --verify as correctness oracle")
    tol = normalize_tolerance(tolerance)
    if tol is not None and allow_different_output:
        raise ValueError("--tolerance and --allow-different-output are mutually exclusive")
    correctness_mode = (
        "semantic_verify" if allow_different_output
        else ("typed_tolerance" if tol is not None else "byte_exact")
    )
    effective_verify_cases = bool(effective_verify) if verify_cases is None else bool(verify_cases)

    incumbent_iter = int(session.get("incumbent_iteration", 0))
    if use_current_binary:
        cand_exe = Path(session["executable"])
        if not cand_exe.is_file():
            raise ValueError(f"current candidate binary missing: {cand_exe}")
        cand_sha = _sha256(cand_exe)
        cand_source = "current_executable"
    else:
        if incumbent_iter <= 0:
            raise ValueError("no promoted candidate yet; promote a win with `iterate --promote` or pass --use-current-binary")
        cand_exe = Path(session["incumbent_binary"])
        cand_sha = str(session["incumbent_sha256"])
        _verify_contained_binary(cand_exe, sdir / "best", cand_sha, "promoted candidate")
        cand_source = f"promoted_iter_{incumbent_iter}"

    if cand_sha == session["frozen_baseline_sha256"]:
        raise ValueError("candidate binary SHA-256 equals frozen baseline; nothing to confirm")

    confirm_dir = sdir / "confirm"
    confirm_dir.mkdir(exist_ok=True)
    confirmed_patch_path = confirm_dir / "confirmed.patch"
    confirmed_patch_sha: str | None = None
    confirmed_base_commit: str | None = None
    if use_current_binary:
        confirmed_base_commit = _git_head_sha(git_root) or session.get("git_head_at_start")
        if git_root is not None:
            cur_patch_bytes, cur_changed, cur_untracked = _git_diff_vs_head(git_root)
            new_untracked = sorted(set(cur_untracked) - set(session.get("initial_untracked") or []))
            cur_patch_sha = hashlib.sha256(cur_patch_bytes).hexdigest()
            if session.get("incumbent_sha256") == cand_sha and session.get("incumbent_patch_sha256"):
                if cur_patch_sha != session["incumbent_patch_sha256"]:
                    raise ValueError(
                        "working-tree diff differs from the patch recorded for this binary SHA-256; "
                        "rebuild the binary before `--use-current-binary` or omit `--use-current-binary`"
                    )
            matching_hist = [
                h for h in history
                if h.get("candidate_sha256") == cand_sha and h.get("patch_sha256")
            ]
            if matching_hist and all(h.get("patch_sha256") != cur_patch_sha for h in matching_hist):
                raise ValueError(
                    "working-tree diff differs from the iteration patch that produced this binary SHA-256; "
                    "rebuild the binary before `--use-current-binary`"
                )
            inc_base = session.get("incumbent_base_commit") or session.get("git_head_at_start")
            known_exact_patch = bool(
                (
                    session.get("incumbent_sha256") == cand_sha
                    and session.get("incumbent_patch_sha256") == cur_patch_sha
                    and confirmed_base_commit == inc_base
                )
                or any(
                    h.get("candidate_sha256") == cand_sha
                    and h.get("patch_sha256") == cur_patch_sha
                    and confirmed_base_commit == (h.get("base_commit") or session.get("git_head_at_start"))
                    for h in history
                )
            )
            _SOURCE_BUILD_SUFFIXES = {
                ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx",
                ".inl", ".inc", ".ipp", ".s", ".S", ".rs", ".zig", ".go",
            }
            _SOURCE_BUILD_NAMES = {
                "Makefile", "makefile", "GNUmakefile", "CMakeLists.txt",
                "Cargo.toml", "Cargo.lock", "build.zig", "build.zig.zon",
            }

            def _is_untracked_source_or_build(rel_path: str) -> bool:
                pp = Path(rel_path)
                if any(part.endswith(".dSYM") for part in pp.parts):
                    return False
                return pp.suffix in _SOURCE_BUILD_SUFFIXES or pp.name in _SOURCE_BUILD_NAMES

            new_untracked_sources = [r for r in new_untracked if _is_untracked_source_or_build(r)]
            cand_mtime_ns = cand_exe.stat().st_mtime_ns
            for rel_u in new_untracked_sources:
                src_u = git_root / rel_u
                try:
                    st_u = os.lstat(src_u)
                except OSError:
                    continue
                if stat.S_ISREG(st_u.st_mode) and st_u.st_mtime_ns > cand_mtime_ns:
                    raise ValueError(
                        f"untracked source/build file `{rel_u}` was modified after candidate binary `{cand_exe}` was built; "
                        "rebuild the binary before `--use-current-binary`"
                    )
            if not known_exact_patch:
                if (
                    not cur_patch_bytes.strip()
                    and not new_untracked_sources
                    and confirmed_base_commit == session.get("git_head_at_start")
                ):
                    raise ValueError(
                        "working-tree diff vs HEAD is empty even though candidate binary differs from frozen baseline "
                        "(source may have been reverted after build); rebuild or restore source before `--use-current-binary`"
                    )
                tracked_files = list(cur_changed)
                git_bin = shutil.which("git")
                if git_bin:
                    try:
                        ls_proc = _exec_runner(
                            [git_bin, "--no-optional-locks", "ls-files", "-z"], 15, cwd=git_root
                        )
                        if ls_proc.returncode == 0:
                            tracked_files = sorted(
                                set(cur_changed) | {p for p in ls_proc.stdout.split("\0") if p}
                            )
                    except (OSError, subprocess.SubprocessError):
                        pass
                cur_changed_set = set(cur_changed)
                for rel in tracked_files:
                    src_p = git_root / rel
                    try:
                        st_src = os.lstat(src_p)
                    except FileNotFoundError:
                        if rel in cur_changed_set:
                            try:
                                if src_p.parent.stat().st_mtime_ns > cand_mtime_ns:
                                    raise ValueError(
                                        f"tracked file `{rel}` was deleted after candidate binary `{cand_exe}` was built; "
                                        "rebuild the binary before `--use-current-binary`"
                                    )
                            except OSError:
                                pass
                        continue
                    if stat.S_ISREG(st_src.st_mode) and st_src.st_mtime_ns > cand_mtime_ns:
                        raise ValueError(
                            f"working-tree file `{rel}` was modified after candidate binary `{cand_exe}` was built; "
                            "rebuild the binary before `--use-current-binary` or confirm a promoted iteration"
                        )
            _write_bytes_atomic(confirmed_patch_path, cur_patch_bytes)
            confirmed_patch_sha = _sha256(confirmed_patch_path)
        else:
            confirmed_patch_path.unlink(missing_ok=True)
    else:
        confirmed_base_commit = session.get("incumbent_base_commit") or session.get("git_head_at_start")
        rec_patch_sha = session.get("incumbent_patch_sha256")
        best_patch = sdir / "best" / "promoted.patch"
        if best_patch.is_symlink():
            raise ValueError("best/promoted.patch must not be a symlink")
        if best_patch.is_file():
            actual_best_sha = _sha256(best_patch)
            if rec_patch_sha and actual_best_sha != rec_patch_sha:
                raise ValueError("best/promoted.patch SHA-256 changed since promotion")
            _copy_file_atomic(best_patch, confirmed_patch_path)
            confirmed_patch_sha = _sha256(confirmed_patch_path)
        elif rec_patch_sha:
            raise ValueError("best/promoted.patch is missing since promotion")
        else:
            confirmed_patch_path.unlink(missing_ok=True)
    clean_outputs = [Path(p) for p in session.get("clean_outputs", [])]
    for cp in clean_outputs:
        _assert_not_symlink_path(cp, label="clean_outputs entry")

    advisories: list[str] = []
    base_build_sha = session.get("build_cmd_sha256")
    if use_current_binary:
        cand_build_sha = None
        build_recipe_changed = None
        advisories.append(
            "Candidate was taken from the current repo binary (--use-current-binary); its build recipe is unverified."
        )
    else:
        cand_build_sha = session.get("incumbent_build_cmd_sha256")
        build_recipe_changed = (
            None if base_build_sha is None else (cand_build_sha != base_build_sha)
        )
    if build_recipe_changed:
        if allow_build_change:
            advisories.append(
                "Build command differs from the session baseline (allowed via --allow-build-change); "
                "the gain is confounded by the recipe change."
            )
        else:
            advisories.append(
                "Build command differs from the session baseline; candidate cannot be SHIP_READY "
                "without --allow-build-change."
            )
    elif build_recipe_changed is None and not use_current_binary:
        advisories.append(
            "Session has no recorded build command; candidate and baseline build recipes were not compared."
        )
    if not use_current_binary and build_recipe_changed is not None:
        advisories.append(
            "Build-recipe parity compares the effective build command string; flags resolved inside the "
            "build system (e.g. Makefile defaults) are not independently fingerprinted."
        )
    if tol is not None:
        advisories.append(
            "Typed tolerance applies to decimal/exponent numbers in stdout only; integers, non-numeric bytes, "
            "and output-file digests remain byte-exact."
        )
    if not held_out:
        advisories.append("No --held-out workloads supplied: generalization beyond the tuning input was not checked. "
                          + HELD_OUT_HINT)
    if not test_cmds:
        advisories.append("No --test-cmd unit/adversarial edge-case suite supplied: edge cases beyond the tuning input were not checked.")
    if not control or rounds < 5:
        advisories.append("Confirmation ran with weakened timing gates (--no-control or rounds < 5); cannot reach SHIP_READY.")

    # --- Gate 1: Fresh independent cumulative confirmation on original workload ---
    confirm_verify_records: list[dict[str, Any]] = []
    prim_cand_argv = [str(cand_exe), *session["baseline_argv"][1:]]
    prim_stdout = confirm_dir / "primary_stdout.bin"
    prim_parity_ok = False
    prim_parity_error: str | None = None
    prim_error: str | None = None
    prim_tolerance_evidence: dict[str, Any] | None = None
    prim_base_bytes: bytes | None = None
    prim_verify_record: dict[str, Any] | None = None
    if tol is not None and not allow_different_output:
        prim_base_path = confirm_dir / "primary_base_stdout.bin"
        try:
            pbs = exec_with_counters(
                session["baseline_argv"], label="confirm_primary_base", cwd=work_cwd,
                stdout_path=prim_base_path, timeout_s=timeout_seconds, clean_outputs=clean_outputs,
                stdin_path=stdin_path,
            )
            if pbs.timed_out or pbs.exit_code != session["baseline"]["exit_code"]:
                prim_error = "frozen baseline re-run failed under typed tolerance"
                prim_parity_error = prim_error
            else:
                prim_base_bytes = _read_stdout_for_tolerance(prim_base_path)
        finally:
            prim_base_path.unlink(missing_ok=True)
    prim_cands, _, _ = _candidate_output_paths(prim_cand_argv, work_cwd, None)
    prim_explicit = set(clean_outputs)
    prim_pre = _snapshot_paths(prim_cands)
    prim_input_mutated: Path | None = None
    try:
        with _ProtectedInputs(prim_cands, prim_explicit) as prim_guard:
            ps = exec_with_counters(
                prim_cand_argv, label="confirm_primary_parity", cwd=work_cwd,
                stdout_path=prim_stdout, timeout_s=timeout_seconds, clean_outputs=clean_outputs,
                stdin_path=stdin_path,
            )
            prim_post = _snapshot_paths(prim_cands)
            for p_in in prim_cands:
                if prim_pre[p_in][0] and p_in not in prim_explicit:
                    if (
                        not prim_post[p_in][0]
                        or prim_pre[p_in][1:4] != prim_post[p_in][1:4]
                        or prim_guard.changed_content(p_in)
                    ):
                        prim_input_mutated = p_in
                        prim_guard.restore_all()
                        break
        if prim_input_mutated is not None:
            prim_error = (
                f"candidate deleted or modified pre-existing input file: {prim_input_mutated} "
                "(restored from staging backup)"
            )
            prim_parity_error = prim_error
        elif ps.timed_out or ps.exit_code != session["baseline"]["exit_code"]:
            prim_error = f"candidate exited with {ps.exit_code} (timed_out={ps.timed_out}): {ps.error or ''}"
            prim_parity_error = prim_error
        else:
            out_ok = True
            if not allow_different_output:
                if tol is None:
                    if _sha256(prim_stdout) != session["baseline"]["stdout_sha256"]:
                        prim_error = "candidate stdout differs from frozen baseline"
                        prim_parity_error = prim_error
                        out_ok = False
                elif prim_base_bytes is None:
                    out_ok = False
                else:
                    comparison = compare_stdout(
                        prim_base_bytes, _read_stdout_for_tolerance(prim_stdout), tol)
                    if not comparison["ok"]:
                        prim_error = f"candidate stdout exceeds typed tolerance: {comparison['detail']}"
                        prim_parity_error = prim_error
                        out_ok = False
                    else:
                        prim_tolerance_evidence = comparison["observed_error"]
            if out_ok and not allow_different_output:
                for out_rec in session.get("output_files", []):
                    p = Path(out_rec["path"])
                    if not p.is_file() or p.is_symlink() or _sha256(p) != out_rec["sha256"]:
                        prim_error = f"candidate output file differs from frozen baseline: {out_rec['path']}"
                        prim_parity_error = prim_error
                        out_ok = False
                        break
            if out_ok and effective_verify:
                v_ok, v_err, prim_verify_record = _run_verify_oracle(
                    effective_verify, timeout_s=timeout_seconds, cwd=work_cwd, cand_stdout=prim_stdout,
                    case_kind="primary", case_index=0, case_args=shlex.join(session["baseline_argv"][1:]),
                    output_files=clean_outputs,
                )
                confirm_verify_records.append(prim_verify_record)
                if not v_ok:
                    prim_error = v_err
                    prim_parity_error = v_err
                    out_ok = False
            prim_parity_ok = out_ok
    finally:
        prim_stdout.unlink(missing_ok=True)
        _clean_files(clean_outputs)

    prim_abba: ABBAResult | None = None
    prim_passed = False
    prim_cpu_gate: dict[str, Any] | None = None
    prim_res_stats: dict[str, float | None] = {}
    prim_file_access: dict[str, Any] | None = None
    if prim_parity_ok and file_access_check:
        prim_file_access = check_file_access(
            list(session["baseline_argv"]), prim_cand_argv, cwd=work_cwd, stdin_path=stdin_path,
            timeout_s=timeout_seconds * 5, clean=lambda: _clean_files(clean_outputs), allow=allow_file_access,
            since=_session_started(session))
        if prim_file_access["findings"]:
            prim_error = ("candidate touches files the baseline does not (a disk cache makes timed runs warm): "
                          + describe_findings(prim_file_access["findings"]))
            prim_parity_ok = False
        elif not prim_file_access["available"]:
            advisories.append(f"File-access check unavailable ({prim_file_access['reason']}): a candidate that "
                              "caches results on disk would run warm in timed runs. SHIP_READY needs the check; "
                              "pass --no-file-access-check to waive it explicitly.")
    elif not file_access_check:
        advisories.append("File-access check waived (--no-file-access-check): disk caches were not ruled out.")
    # Every recorded case is parity-checked here too (cheap; --use-current-binary skips iterate's checks).
    confirm_cases: dict[str, Any] | None = None
    if session.get("cases"):
        case_error, confirm_cases = _check_cases(
            session, cand_exe=str(cand_exe), work_cwd=work_cwd, stdin_path=stdin_path, timeout_s=timeout_seconds,
            scratch=confirm_dir, tol=tol, allow_different_output=allow_different_output,
            verify_cmd=effective_verify, verify_cases=effective_verify_cases,
            verify_records=confirm_verify_records)
        confirm_cases["error"] = case_error
        _clean_files(clean_outputs)
    expected_prim_files = (
        ({rec["path"]: rec["sha256"] for rec in session.get("output_files", [])} or None)
        if not allow_different_output else None
    )
    if prim_parity_ok:
        try:
            prim_abba = run_abba_comparison(
                list(session["baseline_argv"]), prim_cand_argv,
                rounds=rounds, cwd=work_cwd, fixed_work=True,
                control=control, wait_quiet_s=wait_quiet_seconds, pin_cpu=pin_cpu,
                timeout_s=timeout_seconds, clean_outputs=clean_outputs,
                baseline_label="baseline", candidate_label="candidate",
                stdin_path=stdin_path, batch=batch, cpu_time_tier=evidence == "cpu-time" and not hunt_saw_pmu,
                expected_stdout_sha256=(session["baseline"]["stdout_sha256"]
                                        if tol is None and not allow_different_output else None),
                expected_output_files=expected_prim_files,
            )
        finally:
            _clean_files(clean_outputs)
        prim_res_stats = _abba_rss_energy(prim_abba)
        prim_passed = bool(
            control and rounds >= 5
            and accepts_optimization(prim_abba, parity_passed=True)
            and uncertainty_supports_gain(prim_abba)
        )
        if evidence == "cpu-time" and not prim_abba.pmu_ok:
            prim_cpu_gate = cpu_time_tier_gate(prim_abba, hunt_saw_pmu=hunt_saw_pmu)
            if not control:
                prim_cpu_gate["passed"] = False
                prim_cpu_gate["reasons"].append("A/A controls are disabled (--no-control)")
        if prim_abba.ok and 1.0 < prim_abba.cycle_reduction_ratio < 1.08:
            advisories.append(
                f"Small gain ({prim_abba.cycle_reduction_ratio:.3f}x cycles): verify robustness to code layout "
                "(e.g. `-falign-loops=64` or shifted link order) before attributing to microarchitecture."
            )
        if not prim_passed and prim_error is None and not (prim_cpu_gate and prim_cpu_gate["passed"]):
            prim_error = "; ".join((prim_cpu_gate or {}).get("reasons") or []) or "; ".join(prim_abba.warnings) \
                or prim_abba.verdict

    primary_summary: dict[str, Any] = {
        "parity_ok": prim_parity_ok,
        "passed": prim_passed,
        "cpu_time_gate": prim_cpu_gate,
        "error": prim_error,
        "verification": prim_verify_record,
        "resource_stats": prim_res_stats,
        "abba": prim_abba.to_dict() if prim_abba else None,
        "file_access": prim_file_access,
    }

    # --- Gate 2: Held-out workloads (exact baseline vs candidate parity + non-regression ABBA) ---
    held_out_results: list[dict[str, Any]] = []
    # Recorded `hunt --case` workloads are timed too, but reported apart from --held-out:
    # the agent saw them every iteration, so they are not held-out evidence.
    seen_args = {tuple(shlex.split(raw)) for raw in held_out} | {tuple(session["baseline_argv"][1:])}
    timed_cases: list[tuple[int, dict[str, Any]]] = []
    for rec_idx, case in enumerate(session.get("cases") or [], start=1):
        if len(timed_cases) >= recorded_cases:
            break
        if case.get("exit_code") == 0 and tuple(case["args"]) not in seen_args:
            seen_args.add(tuple(case["args"]))
            timed_cases.append((rec_idx, case))
    if timed_cases:
        per_run_s = sum(float(c.get("wall_ms") or 0.0) for _, c in timed_cases) / 1000.0
        estimate = per_run_s * rounds * 4 * (3 if control else 1) + per_run_s * 4
        print(f"confirm: timing {len(timed_cases)} recorded case(s) as well, about {estimate:.0f} s "
              "(--recorded-cases 0 skips them)", file=sys.stderr)
    items = (
        [(ho_idx, raw, "held_out") for ho_idx, raw in enumerate(held_out, start=1)]
        + [(rec_idx, case["raw"], "recorded") for rec_idx, case in timed_cases]
    )
    for idx, (case_ord, raw_args, item_kind) in enumerate(items, start=1):
        extra_args = shlex.split(raw_args)
        ho_base_argv = [str(frozen_exe), *extra_args]
        ho_cand_argv = [str(cand_exe), *extra_args]
        _reject_known_destructive_argv(
            [str(session["original_argv"][0]), *extra_args], context=f"held-out #{idx}", cwd=work_cwd
        )
        ho_cands, _, ho_flagged = _candidate_output_paths(ho_base_argv, work_cwd, None)
        ho_pre = _snapshot_paths(ho_cands)
        for fp in ho_flagged:
            if ho_pre[fp][0]:
                raise ValueError(f"held-out #{idx} output path already exists before run: {fp}")

        b_out_f = confirm_dir / f"ho_{idx}_base_stdout.bin"
        c_out_f = confirm_dir / f"ho_{idx}_cand_stdout.bin"
        ho_clean: list[Path] = []
        ho_out_hashes: dict[Path, str] = {}
        ho_parity = False
        ho_parity_err: str | None = None
        ho_err: str | None = None
        ho_verify_rec: dict[str, Any] | None = None
        ho_abba: ABBAResult | None = None
        ho_passed = False
        ho_cpu_gate: dict[str, Any] | None = None
        ho_batch = 1
        ho_stdout_sha: str | None = None
        ho_verdict = "PARITY_FAILED"
        try:
            with _ProtectedInputs(ho_cands, set()) as ho_guard:
                bs = exec_with_counters(ho_base_argv, label=f"ho_{idx}_base", cwd=work_cwd, stdout_path=b_out_f,
                                        timeout_s=timeout_seconds, stdin_path=stdin_path)
                ho_post = _snapshot_paths(ho_cands)
                for p in ho_cands:
                    ex0, sz0, mt0, ino0, _ = ho_pre[p]
                    ex1, sz1, mt1, ino1, lnk1 = ho_post[p]
                    if ex0 and (
                        not ex1
                        or (sz0, mt0, ino0) != (sz1, mt1, ino1)
                        or ho_guard.changed_content(p)
                    ):
                        ho_guard.restore_all()
                        raise ValueError(f"held-out #{idx} deleted or mutated pre-existing file: {p}")
                    if not ex0 and ex1 and lnk1:
                        ho_guard.restore_all()
                        raise ValueError(f"held-out #{idx} created a symlink output: {p}")
                for p in ho_cands:
                    if not ho_pre[p][0] and ho_post[p][0] and not ho_post[p][4]:
                        ho_out_hashes[p] = _sha256(p)
                        ho_clean.append(p)

                if bs.timed_out or bs.exit_code != 0:
                    ho_err = f"held-out baseline failed (exit={bs.exit_code}, timed_out={bs.timed_out})"
                    ho_parity_err = ho_err
                else:
                    # Batch per case: one session-wide N could make a long held-out case time out.
                    ho_batch = _auto_batch(bs.wall_ms) if batch > 1 else 1
                    base_stdout_sha = _sha256(b_out_f)
                    ho_stdout_sha = base_stdout_sha
                    cs = exec_with_counters(
                        ho_cand_argv, label=f"ho_{idx}_cand", cwd=work_cwd,
                        stdout_path=c_out_f, timeout_s=timeout_seconds, clean_outputs=ho_clean,
                        stdin_path=stdin_path,
                    )
                    ho_cand_post = _snapshot_paths(ho_cands)
                    cand_input_mutated: Path | None = None
                    for p in ho_cands:
                        ex0, sz0, mt0, ino0, _ = ho_pre[p]
                        ex2, sz2, mt2, ino2, _ = ho_cand_post[p]
                        if ex0 and (
                            not ex2
                            or (sz0, mt0, ino0) != (sz2, mt2, ino2)
                            or ho_guard.changed_content(p)
                        ):
                            cand_input_mutated = p
                            break
                    if cand_input_mutated is not None:
                        ho_guard.restore_all()
                        ho_err = (
                            f"held-out #{idx} candidate deleted or mutated pre-existing input file: "
                            f"{cand_input_mutated} (restored from staging backup)"
                        )
                        ho_parity_err = ho_err
                    elif cs.timed_out or cs.exit_code != bs.exit_code:
                        ho_err = f"held-out candidate failed (exit={cs.exit_code}, timed_out={cs.timed_out})"
                        ho_parity_err = ho_err
                    else:
                        stdout_ok = True
                        if not allow_different_output:
                            if tol is None:
                                stdout_ok = _sha256(c_out_f) == base_stdout_sha
                            else:
                                comparison = compare_stdout(
                                    _read_stdout_for_tolerance(b_out_f),
                                    _read_stdout_for_tolerance(c_out_f), tol)
                                stdout_ok = bool(comparison["ok"])
                                if not stdout_ok:
                                    ho_err = (
                                        "held-out candidate stdout exceeds typed tolerance: "
                                        + str(comparison["detail"])
                                    )
                            if not stdout_ok and ho_err is None:
                                ho_err = "held-out candidate stdout differs from frozen baseline"
                        files_ok = True
                        if stdout_ok and not allow_different_output:
                            for p, exp_sha in ho_out_hashes.items():
                                if not p.is_file() or p.is_symlink() or _sha256(p) != exp_sha:
                                    ho_err = f"held-out candidate output differs: {p}"
                                    files_ok = False
                                    break
                        verify_ok = True
                        existing_rec = (
                            next(
                                (r for r in confirm_verify_records
                                 if r.get("kind") == "recorded" and r.get("args") == raw_args),
                                None,
                            )
                            if item_kind == "recorded"
                            else None
                        )
                        if existing_rec is not None:
                            ho_verify_rec = existing_rec
                            if existing_rec.get("verified") is True and existing_rec.get("passed") is not True:
                                verify_ok = False
                                ho_err = f"recorded case #{idx} failed --verify"
                                ho_verdict = "VERIFY_FAILED"
                            elif not existing_rec.get("verified") and allow_different_output:
                                verify_ok = False
                                ho_err = f"recorded case #{idx}: semantic --verify oracle did not cover this case"
                                ho_verdict = "VERIFY_SKIPPED"
                        elif stdout_ok and files_ok and effective_verify and effective_verify_cases:
                            v_ok, v_err, ho_verify_rec = _run_verify_oracle(
                                effective_verify, timeout_s=timeout_seconds, cwd=work_cwd, cand_stdout=c_out_f,
                                case_kind=item_kind, case_index=case_ord, case_args=raw_args,
                                output_files=ho_clean, base_stdout=b_out_f,
                            )
                            confirm_verify_records.append(ho_verify_rec)
                            if not v_ok:
                                verify_ok = False
                                ho_err = f"held-out #{idx} {v_err}"
                                ho_verdict = "VERIFY_FAILED"
                        elif stdout_ok and files_ok and (allow_different_output or effective_verify):
                            ho_verify_rec = {
                                "kind": item_kind, "index": case_ord, "args": raw_args,
                                "output_files": [str(p) for p in ho_clean],
                                "verified": False, "passed": None, "reason": "oracle_disabled_for_cases",
                            }
                            confirm_verify_records.append(ho_verify_rec)
                            if allow_different_output:
                                verify_ok = False
                                ho_err = f"held-out #{idx}: semantic --verify oracle did not cover this case"
                                ho_verdict = "VERIFY_SKIPPED"
                        ho_parity = bool(stdout_ok and files_ok and verify_ok)
                        if not ho_parity:
                            ho_parity_err = ho_err or "held-out parity check failed"
        finally:
            b_out_f.unlink(missing_ok=True)
            c_out_f.unlink(missing_ok=True)
            _clean_files(ho_clean)

        ho_file_access: dict[str, Any] | None = None
        if ho_parity and file_access_check:
            ho_file_access = check_file_access(
                ho_base_argv, ho_cand_argv, cwd=work_cwd, stdin_path=stdin_path, timeout_s=timeout_seconds * 5,
                clean=lambda: _clean_files(ho_clean), allow=allow_file_access,
                since=_session_started(session))
            if ho_file_access["findings"]:
                ho_parity = False
                ho_err = ("candidate touches files the baseline does not: "
                          + describe_findings(ho_file_access["findings"]))
                ho_parity_err = ho_err
        if ho_parity:
            expected_ho_files = (
                ({str(p): h for p, h in ho_out_hashes.items()} or None)
                if not allow_different_output else None
            )
            try:
                ho_abba = run_abba_comparison(
                    ho_base_argv, ho_cand_argv,
                    rounds=rounds, cwd=work_cwd, fixed_work=True,
                    control=control, wait_quiet_s=wait_quiet_seconds, pin_cpu=pin_cpu,
                    timeout_s=timeout_seconds, clean_outputs=ho_clean,
                    baseline_label=f"ho_{idx}_base", candidate_label=f"ho_{idx}_cand",
                    stdin_path=stdin_path, batch=ho_batch, cpu_time_tier=evidence == "cpu-time" and not hunt_saw_pmu,
                    expected_stdout_sha256=(ho_stdout_sha if tol is None and not allow_different_output
                                            else None),
                    expected_output_files=expected_ho_files,
                )
            finally:
                _clean_files(ho_clean)
            if evidence == "cpu-time" and ho_abba is not None and not ho_abba.pmu_ok:
                ho_cpu_gate = cpu_time_nonregression_gate(ho_abba, hunt_saw_pmu=hunt_saw_pmu,
                                                          min_ratio=min_held_out_ratio)
                if not control:
                    ho_cpu_gate["passed"] = False
                    ho_cpu_gate["reasons"].append("A/A controls are disabled (--no-control)")
            ho_passed = bool(
                ho_abba.ok and ho_abba.pmu_ok and ho_abba.residency_known
                and ho_abba.quiet_for_timing
                and ho_abba.min_pcore_share is not None and ho_abba.min_pcore_share >= 0.90
                and (all((ho_abba.hardware_gate.get(m) or {}).get("lower", 0) >= min_held_out_ratio
                         for m in ("cycles", "wall")) if ho_abba.hardware_gate else ho_abba.noise_cv_pct <= 8.0)
                and ho_abba.wall_speedup >= min_held_out_ratio
                and ho_abba.cycle_reduction_ratio >= min_held_out_ratio
                and (control and rounds >= 5)
            )
            if ho_passed:
                ho_verdict = "HELD_OUT_FASTER" if ho_abba.verdict == "VERIFIED_FASTER" else "HELD_OUT_NONREGRESSION"
            elif ho_cpu_gate is not None:
                ho_verdict = ("HELD_OUT_NONREGRESSION_CPU_TIME" if ho_cpu_gate["passed"]
                              else "HELD_OUT_CPU_TIME_GATE_FAILED")
            elif not ho_abba.ok:
                ho_verdict = ho_abba.verdict
            elif ho_abba.wall_speedup < min_held_out_ratio or ho_abba.cycle_reduction_ratio < min_held_out_ratio:
                ho_verdict = "HELD_OUT_REGRESSION"
            else:
                ho_verdict = f"HELD_OUT_UNCONFIRMED_{ho_abba.verdict}"

        held_out_results.append({
            "args_str": raw_args,
            "kind": item_kind,
            "file_access": ho_file_access,
            "parity_ok": ho_parity,
            "parity_error": ho_parity_err,
            "verification": ho_verify_rec,
            "passed": ho_passed,
            "cpu_time_gate": ho_cpu_gate,
            "batch": ho_batch,
            "verdict": ho_verdict,
            "wall_speedup": ho_abba.wall_speedup if (ho_abba and ho_abba.ok) else None,
            "cycle_reduction_ratio": ho_abba.cycle_reduction_ratio if (ho_abba and ho_abba.ok and ho_abba.pmu_ok) else None,
            "error": ho_err,
            "abba": ho_abba.to_dict() if ho_abba else None,
        })

    # --- Gate 3: Project unit tests & differential edge-case commands ---
    test_results: list[dict[str, Any]] = []
    test_env = {
        "CPU_XRAY_BASELINE_BIN": str(frozen_exe),
        "CPU_XRAY_CANDIDATE_BIN": str(cand_exe),
        "CPU_XRAY_SESSION_DIR": str(sdir),
        "CPU_XRAY_REPO": str(repo) if repo else "",
    }
    test_cwd = repo or work_cwd
    for cmd_str in test_cmds:
        t0 = time.monotonic()
        try:
            tp = _run_shell_cmd(cmd_str, max(timeout_seconds, 180.0), cwd=test_cwd, extra_env=test_env)
            elapsed = (time.monotonic() - t0) * 1000.0
            passed = tp.returncode == 0
            detail = "" if passed else ((tp.stderr or "") + "\n" + (tp.stdout or "")).strip()[-600:]
            exit_code = tp.returncode
        except subprocess.TimeoutExpired:
            elapsed = (time.monotonic() - t0) * 1000.0
            passed = False
            detail = f"timed out after {max(timeout_seconds, 180.0):.0f}s"
            exit_code = 124
        except OSError as exc:
            elapsed = (time.monotonic() - t0) * 1000.0
            passed = False
            detail = str(exc)
            exit_code = 127
        test_results.append({
            "command": cmd_str,
            "passed": passed,
            "exit_code": exit_code,
            "wall_ms": round(elapsed, 1),
            "detail": detail,
        })

    ho_pass_count = sum(1 for h in held_out_results if h["passed"] and h["parity_ok"] and not h.get("parity_error"))
    test_pass_count = sum(1 for t in test_results if t["passed"])
    file_access_ok = (not file_access_check) or bool(prim_file_access and prim_file_access.get("available"))
    expected_confirm_verify_count = (
        (1 if session["baseline"]["exit_code"] == 0 else 0)
        + sum(1 for c in (session.get("cases") or []) if c.get("exit_code") == 0)
        + len(held_out)
    )
    unverified_confirm_cases = [r for r in confirm_verify_records if not r.get("verified")]
    all_verify_cases_covered = (
        len(confirm_verify_records) >= expected_confirm_verify_count
        and bool(confirm_verify_records)
        and not unverified_confirm_cases
        and all(r.get("passed") is True for r in confirm_verify_records)
    )
    oracle_coverage_ok = (not allow_different_output and not effective_verify) or all_verify_cases_covered
    if (allow_different_output or effective_verify) and unverified_confirm_cases:
        advisories.append(
            f"--verify oracle did not cover {len(unverified_confirm_cases)} case(s); "
            "shipping verdict is withheld until every case is verified."
        )
    all_parity_ok = bool(
        prim_parity_ok
        and prim_parity_error is None
        and all(h["parity_ok"] and not h.get("parity_error") for h in held_out_results)
        and not (confirm_cases and confirm_cases.get("error"))
    )
    gates_ok = bool(
        all_parity_ok
        and oracle_coverage_ok
        and test_pass_count == len(test_results)
        and not (build_recipe_changed and not allow_build_change)
        and file_access_ok
    )
    if confirm_cases and confirm_cases.get("error"):
        advisories.append(f"Recorded case parity failed: {confirm_cases['error']}")
    try:
        _session_stdin(session, sdir)
    except ValueError as exc:
        gates_ok = False
        advisories.append(f"Frozen stdin changed during confirmation: {exc}")
    # SHIP_READY (and exit 0 without --evidence cpu-time) stays hardware-only.
    ship_ready = bool(prim_passed and ho_pass_count == len(held_out_results) and gates_ok)
    ship_ready_cpu_time = bool(
        not ship_ready and evidence == "cpu-time" and gates_ok
        and prim_cpu_gate is not None and prim_cpu_gate["passed"]
        and all(
            h["parity_ok"] and not h.get("parity_error")
            and (h["passed"] or (h.get("cpu_time_gate") or {}).get("passed"))
            for h in held_out_results
        )
    )
    ship_ready_tier = "hardware" if ship_ready else ("cpu_time" if ship_ready_cpu_time else None)
    if ship_ready_cpu_time:
        advisories.append("SHIP_READY_CPU_TIME: gates passed on task-clock CPU time with A/A controls and a "
                          "wall-time co-gate, not on hardware counters. Re-run confirm on a host with a PMU "
                          "for hardware-grade evidence.")
    advisories.append("Warm-cache execution measured; cold-disk/first-touch I/O regimes are not established unless explicitly tested.")

    report: dict[str, Any] = {
        "ok": True,
        "ship_ready": ship_ready,
        "ship_ready_tier": ship_ready_tier,
        "verdict": {"hardware": "SHIP_READY", "cpu_time": "SHIP_READY_CPU_TIME"}.get(ship_ready_tier or "",
                                                                                     "NEEDS_WORK"),
        "evidence": evidence,
        "batch": batch,
        "stdin": session.get("stdin"),
        "session_dir": str(sdir),
        "baseline_binary": str(frozen_exe),
        "baseline_sha256": session["frozen_baseline_sha256"],
        "candidate_binary": str(cand_exe),
        "candidate_sha256": cand_sha,
        "candidate_source": cand_source,
        "base_commit": confirmed_base_commit,
        "patch_path": str(confirmed_patch_path) if confirmed_patch_sha is not None else None,
        "patch_sha256": confirmed_patch_sha,
        "correctness_mode": correctness_mode,
        "verification": {
            "mode": correctness_mode,
            "verify_cmd_configured": bool(effective_verify),
            "expected_cases": expected_confirm_verify_count,
            "all_cases_covered": all_verify_cases_covered,
            "cases": confirm_verify_records,
        } if (effective_verify or allow_different_output) else None,
        "tolerance": tol,
        "tolerance_evidence": prim_tolerance_evidence,
        "build_recipe": {
            "baseline_cmd": session.get("build_cmd"),
            "baseline_sha256": base_build_sha,
            "candidate_cmd": None if use_current_binary else session.get("incumbent_build_cmd"),
            "candidate_sha256": cand_build_sha,
            "changed": build_recipe_changed,
            "change_allowed": bool(allow_build_change),
        },
        "primary": primary_summary,
        "held_out": held_out_results,
        "held_out_passed": ho_pass_count,
        "cases": confirm_cases,
        "tests": test_results,
        "tests_passed": test_pass_count,
        "advisories": advisories,
    }
    brief = _render_confirm_brief(report)
    brief_path = confirm_dir / "confirm_brief.md"
    _write_text_atomic(brief_path, brief)
    _write_json_atomic(confirm_dir / "confirm_report.json", report)
    report["brief_path"] = str(brief_path)
    return report


def session_status(session_dir: str | Path) -> dict[str, Any]:
    """Return a concise overview of a ``hunt`` session and all recorded iterations."""
    sdir = Path(session_dir).resolve(strict=True)
    session, history = _load_validated_session(sdir)
    accepted = [h for h in history if h.get("accepted") or h.get("accepted_tier")]
    # The promoted incumbent is the best by construction: each promotion beat the
    # previous incumbent. Ranking by cycles would be arbitrary for CPU-time rows.
    best_iter = session.get("incumbent_iteration") or session.get("best_iteration")
    best = next((h for h in history if h.get("iter") == best_iter), None) if best_iter else None
    if best is None and accepted:
        best = accepted[-1]
    return {
        "ok": True,
        "session_dir": str(sdir),
        "command": " ".join(session.get("original_argv") or []),
        "repo": session.get("repo"),
        "build_cmd": session.get("build_cmd"),
        "target": {
            "function": (session.get("target") or {}).get("function"),
            "source_file": (session.get("target") or {}).get("source_file"),
            "source_line": (session.get("target") or {}).get("source_line"),
            "exclusive_pct": (session.get("target") or {}).get("exclusive_pct"),
            "regime": (session.get("target") or {}).get("regime"),
        },
        "baseline_wall_ms": session["baseline"]["wall_ms"],
        "iterations_count": len(history),
        "accepted_count": len(accepted),
        "best_accepted": best,
        "best_promoted_iteration": session.get("best_iteration"),
        "incumbent_iteration": session.get("incumbent_iteration", 0),
        "history": history,
    }
