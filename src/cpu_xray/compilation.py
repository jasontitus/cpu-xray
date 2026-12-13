"""Sealed C/C++ compilation provenance: the recipe, its inputs, and the baseline artifact.

Ported from metal-xray's ``capture_provenance`` (same author, MIT). GPU function
constants and metallib linking do not apply; the CPU contract is:

  - every source, depfile-discovered in-tree header, explicit header, link input,
    system header, and compiler binary is hashed;
  - ``mode`` is ``"objects"`` (default, for C/C++ library TUs without ``main``)
    or ``"executable"`` (links declared TUs and ``link_inputs`` into a binary);
  - strict finite allowlists govern compile/link flags, macro definitions, and
    the build environment;
  - the sealed bundle recompiles its own frozen copy twice and requires the two
    baseline builds to be byte-identical;
  - a candidate must replace a declared source or sealed header (by basename or
    explicit ``sealed_rel=candidate_path`` mapping) under the exact same recipe,
    stay inside the sealed dependency closure, and define the declared
    entrypoint.

A sealed document hashes its own canonical JSON, so accidental drift and partial
edits are detected. Public SHA-256 seals are tamper-evident integrity checks, not
cryptographic signatures against an attacker who can rewrite both files and seal;
build commands and candidate C code remain trusted local code, not a sandbox.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
from typing import Any

from .profiler import _exec_runner

KIND = "cpu-compilation"
CANDIDATE_KIND = "cpu-candidate"
VERSION = 1
MAX_BYTES = 512 * 1024 * 1024
MAX_FILES = 16384
_DEP_TARGET = "cpu_xray_target.o"
_SYSTEM_PREFIXES = (
    "/usr/include", "/usr/lib", "/usr/local/include", "/Library/Developer",
    "/Applications/Xcode.app", "/System/Library", "/opt/homebrew/include",
)
_SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".m", ".mm", ".s", ".S"}
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

# Strict finite allowlists for compile_flags and link_flags (no permissive -f wildcards).
_ALLOWED_COMPILE_EXACT = frozenset({
    "-O", "-O0", "-O1", "-O2", "-O3", "-Os", "-Oz", "-Og", "-Ofast",
    "-g", "-g0", "-g1", "-g2", "-g3", "-ggdb", "-ggdb0", "-ggdb1", "-ggdb2", "-ggdb3",
    "-pedantic", "-pedantic-errors", "-w", "-pipe", "-pthread",
    "-fPIC", "-fpic", "-fPIE", "-fpie",
    "-fstrict-aliasing", "-fno-strict-aliasing",
    "-ffast-math", "-fno-fast-math",
    "-fmath-errno", "-fno-math-errno",
    "-funroll-loops", "-fno-unroll-loops",
    "-fvectorize", "-fno-vectorize",
    "-fslp-vectorize", "-fno-slp-vectorize",
    "-ftree-vectorize", "-fno-tree-vectorize",
    "-fomit-frame-pointer", "-fno-omit-frame-pointer",
    "-fwrapv", "-fno-wrapv",
    "-fexceptions", "-fno-exceptions",
    "-frtti", "-fno-rtti",
    "-ffunction-sections", "-fdata-sections",
    "-fcommon", "-fno-common",
    "-funsigned-char", "-fsigned-char",
    "-fstack-protector", "-fstack-protector-strong", "-fstack-protector-all", "-fno-stack-protector",
    "-fvisibility=hidden", "-fvisibility=default",
    "-fno-trapping-math", "-freciprocal-math", "-fassociative-math",
    "-fno-signed-zeros", "-fmerge-all-constants",
})
_ALLOWED_COMPILE_RE = (
    re.compile(r"^-gdwarf-[2-5]$"),
    re.compile(r"^-std=[A-Za-z0-9_+.-]+$"),
    re.compile(
        r"^-m(?:arch|cpu|tune|fpu|float-abi|abi|cmodel|branch-protection|"
        r"prefer-vector-width|macosx-version-min|targetos)=[A-Za-z0-9_.+-]+$"
    ),
    re.compile(
        r"^-m(?:no-)?(?:64|32|sse[0-9.]*|avx[0-9a-z]*|fma[0-9]*|bmi[0-9]*|popcnt|lzcnt|"
        r"aes|pclmul|sha|neon|crc|crypto|dotprod|sve[0-9]*|ls64|fp16|bf16|i8mm|"
        r"arm|thumb|hard-float|soft-float|relax-all|red-zone)$"
    ),
    re.compile(r"^-W[A-Za-z0-9_=+-]+$"),
)
_FORBIDDEN_W_EXACT_OR_PREFIX = ("-Wp", "-Wl", "-Wa")
_DEFINE_RE = re.compile(r"^-D([A-Za-z_][A-Za-z0-9_]*)(?:=(.*))?$")
_UNDEF_RE = re.compile(r"^-U([A-Za-z_][A-Za-z0-9_]*)$")
_SAFE_MACRO_VAL_RE = re.compile(r'^(?:[A-Za-z0-9_.+-]+|"[^"\\\n\r\x00]*")$')
_FORBIDDEN_MACROS = frozenset({
    # C / C++ keywords
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long",
    "register", "restrict", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "typedef", "union", "unsigned", "void", "volatile", "while", "bool",
    "true", "false", "class", "namespace", "template", "public", "private", "protected",
    "virtual", "new", "delete", "try", "catch", "throw", "using", "nullptr", "constexpr",
    "noexcept", "asm",
    # Driver / libc identifiers
    "strcmp", "strncmp", "memcmp", "memcpy", "memmove", "memset",
    "malloc", "calloc", "realloc", "free", "fopen", "fdopen", "open", "openat",
    "read", "close", "fstat", "fread", "fclose", "fgetc", "printf", "fprintf",
    "snprintf", "vsnprintf", "fflush", "puts", "exit", "_exit", "abort", "main",
    "strtol", "strtoll", "strtoull", "atoi", "atol", "atof", "clock_gettime",
})
_ALLOWED_LINK_EXACT = frozenset({"-pthread", "-pie", "-no-pie", "-rdynamic"})
_ALLOWED_LINK_LIB_RE = re.compile(r"^-l[A-Za-z0-9_.+-]+$")

# Environment hardening: allowlisted host vars + forbidden toolchain/loader keys.
_HOST_ENV_ALLOWLIST = ("PATH", "TMPDIR", "HOME", "USER", "LANG")
_FORBIDDEN_ENV_KEYS = frozenset({
    "PATH", "CPATH", "LIBRARY_PATH", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET",
    "SOURCE_DATE_EPOCH", "ZERO_AR_DATE", "DEVELOPER_DIR", "CFLAGS", "CXXFLAGS",
    "CPPFLAGS", "LDFLAGS", "COMPILER_PATH", "GCC_EXEC_PREFIX", "CCC_OVERRIDE_OPTIONS",
    "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "OBJCPLUS_INCLUDE_PATH",
})
_FORBIDDEN_ENV_PREFIXES = ("LD_", "DYLD_", "CLANG_CONFIG_", "GCC_", "CCC_", "COMPILER_")


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _read_json_text(text: str) -> Any:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError("non-finite JSON constant: " + value)

    return json.loads(text, object_pairs_hook=unique, parse_constant=constant)


def _read_json(path: Path) -> Any:
    return _read_json_text(path.read_text(encoding="utf-8"))


def _reject_symlinks_under(root: Path, rel: str | Path) -> Path:
    """Validate ``rel`` is a contained relative path with zero symlink components under ``root``."""
    rel_path = Path(rel)
    if not str(rel) or rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError("path must be relative and contained: " + str(rel))
    cur = root
    for part in rel_path.parts:
        if part in ("", "."):
            continue
        cur = cur / part
        if cur.is_symlink():
            raise ValueError("symlinks are unsupported in sealed tree: " + str(cur))
    resolved = cur.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)):
        raise ValueError("path escapes root: " + str(rel))
    return resolved


def _fingerprint(path: str | Path, *, allow_symlink: bool = False,
                 reject_hardlinks: bool = False) -> dict[str, Any]:
    raw = Path(path)
    if raw.is_symlink() and not allow_symlink:
        raise ValueError("evidence symlinks are unsupported: " + str(path))
    resolved = raw.resolve(strict=True)
    st = resolved.stat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not a regular file: " + str(path))
    if reject_hardlinks and st.st_nlink > 1:
        raise ValueError("hardlinked file is unsupported in sealed bundle: " + str(path))
    if st.st_size > MAX_BYTES:
        raise ValueError("file exceeds the provenance byte budget: " + str(path))
    return {"path": str(resolved), "sha256": _sha256(resolved), "size": st.st_size}


def _verify_file(record: Any, *, label: str = "artifact", allow_symlink: bool = False,
                 reject_hardlinks: bool = False, expected_path: Path | None = None) -> None:
    if not isinstance(record, dict) or set(record) != {"path", "sha256", "size"}:
        raise ValueError(f"invalid {label} record")
    if (not isinstance(record["path"], str) or not record["path"]
            or not isinstance(record["sha256"], str) or not _SHA256_RE.fullmatch(record["sha256"])
            or type(record["size"]) is not int or not 0 <= record["size"] <= MAX_BYTES):
        raise ValueError(f"malformed {label} record")
    path = Path(record["path"])
    if path.is_symlink() and not allow_symlink:
        raise ValueError(f"symlink not allowed for {label}: {record['path']}")
    try:
        st = path.stat()
    except OSError as error:
        raise ValueError(f"missing {label}: {record['path']}") from error
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"not a regular file for {label}: {record['path']}")
    if reject_hardlinks and st.st_nlink > 1:
        raise ValueError(f"hardlinked {label} is unsupported: {record['path']}")
    if expected_path is not None and path.resolve(strict=True) != expected_path.resolve(strict=True):
        raise ValueError(f"{label} path escapes expected location: {record['path']}")
    if st.st_size != record["size"] or _sha256(path) != record["sha256"]:
        raise ValueError(f"{label} changed since sealing: {record['path']}")


def _write_sealed(path: Path, value: dict[str, Any]) -> dict[str, Any]:
    payload = {key: item for key, item in value.items() if key != "seal"}
    payload["seal"] = {"algorithm": "sha256", "sha256": hashlib.sha256(_json_bytes(payload)).hexdigest()}
    encoded = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return payload


def _load_sealed(path: str | Path) -> dict[str, Any]:
    raw = Path(path)
    if raw.is_symlink():
        raise ValueError("sealed document symlinks are unsupported: " + str(path))
    resolved = raw.resolve(strict=True)
    if not stat.S_ISREG(resolved.stat().st_mode):
        raise ValueError("sealed document is not a regular file: " + str(path))
    document = _read_json(resolved)
    if not isinstance(document, dict):
        raise ValueError("provenance document must be an object")
    seal = document.pop("seal", None)
    if (not isinstance(seal, dict) or set(seal) != {"algorithm", "sha256"}
            or seal.get("algorithm") != "sha256"
            or not isinstance(seal.get("sha256"), str)
            or not _SHA256_RE.fullmatch(seal["sha256"])):
        raise ValueError("provenance is not sealed")
    if hashlib.sha256(_json_bytes(document)).hexdigest() != seal["sha256"]:
        raise ValueError("provenance seal does not match its contents")
    document["seal"] = seal
    return document


def _relative(root: Path, rel: str | Path) -> str:
    resolved = _reject_symlinks_under(root, rel)
    try:
        return str(resolved.relative_to(root.resolve(strict=True)))
    except ValueError as error:
        raise ValueError("path escapes the declared source root: " + str(rel)) from error


def _validate_define_macro(ident: str, value: str | None, name: str, raw: str) -> None:
    if ident.startswith(("cpu_xray_", "CPU_XRAY_", "__")) or ident in _FORBIDDEN_MACROS:
        raise ValueError(f"{name} must not redefine keyword/reserved/stdlib macro: {raw}")
    if value is not None:
        if not value or not _SAFE_MACRO_VAL_RE.fullmatch(value) or "cpu_xray_" in value.lower():
            raise ValueError(f"{name} macro value must be a simple literal or identifier: {raw}")


def validate_flags(value: Any, name: str, *, kind: str = "compile") -> list[str]:
    """Allowlist-validate compiler or linker flags, blocking plumbing/plugin/macro hijacks."""
    if not isinstance(value, list) or any(not isinstance(item, str) or not item or "\x00" in item for item in value):
        raise ValueError(f"{name} must be a list of non-empty strings")
    if kind == "link":
        for item in value:
            if item in _ALLOWED_LINK_EXACT or _ALLOWED_LINK_LIB_RE.fullmatch(item):
                continue
            raise ValueError(f"{name} flag is not in the sealed link allowlist: {item}")
        return list(value)

    for item in value:
        if not item.startswith("-"):
            raise ValueError(f"{name} must not pass positional inputs or response files: {item}")
        if item in _ALLOWED_COMPILE_EXACT:
            continue
        m_def = _DEFINE_RE.fullmatch(item)
        if m_def:
            _validate_define_macro(m_def.group(1), m_def.group(2), name, item)
            continue
        m_undef = _UNDEF_RE.fullmatch(item)
        if m_undef:
            _validate_define_macro(m_undef.group(1), None, name, item)
            continue
        if any(item == p or item.startswith(p + ",") for p in _FORBIDDEN_W_EXACT_OR_PREFIX):
            raise ValueError(f"{name} pass-through flag is forbidden: {item}")
        if any(pattern.fullmatch(item) for pattern in _ALLOWED_COMPILE_RE):
            continue
        raise ValueError(f"{name} flag is not in the sealed compile allowlist: {item}")
    return list(value)


def _driver_abi_flags(compile_flags: list[str], *, include_defines: bool = True) -> list[str]:
    """Extract ABI/target (and already-validated -D/-U) flags for generated harness drivers.

    Warning/standard flags (-W*, -Werror, -pedantic*, -std=*) and optimization/codegen
    flags stay strictly on the library TUs so strict library flags never break the driver.
    """
    kept: list[str] = []
    for item in compile_flags:
        if item in ("-pthread", "-fPIC", "-fpic", "-fPIE", "-fpie") or item.startswith("-m"):
            kept.append(item)
        elif include_defines and item.startswith(("-D", "-U")):
            kept.append(item)
    return kept


def _link_relevant_flags(compile_flags: list[str]) -> list[str]:
    """Filter compile_flags down to flags meaningful on link commands (strips -D/-U/-W/-std/-pedantic)."""
    kept: list[str] = []
    for item in compile_flags:
        if item in ("-pthread", "-fPIC", "-fpic", "-fPIE", "-fpie") or item.startswith(("-O", "-g", "-m")):
            kept.append(item)
    return kept


def _environment(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("environment must be an object")
    for key, item in value.items():
        if not isinstance(key, str) or not _IDENTIFIER_RE.fullmatch(key):
            raise ValueError("invalid environment variable name")
        if key in _FORBIDDEN_ENV_KEYS or any(key.startswith(p) for p in _FORBIDDEN_ENV_PREFIXES):
            raise ValueError("forbidden toolchain/loader environment variable: " + key)
        if not isinstance(item, str) or "\x00" in item:
            raise ValueError("invalid environment value")
    return dict(value)


def _sanitized_env(manifest_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a minimal deterministic environment stripped of toolchain/loader hijack vars."""
    clean = {key: os.environ[key] for key in _HOST_ENV_ALLOWLIST if key in os.environ}
    clean["ZERO_AR_DATE"] = "1"
    clean["LC_ALL"] = "C"
    if manifest_env:
        clean.update(_environment(manifest_env))
    return clean


def _compiler_record(compiler: str, timeout: float) -> dict[str, Any]:
    if not isinstance(compiler, str) or not compiler or "\x00" in compiler:
        raise ValueError("compiler must be a non-empty string")
    candidate = compiler if os.path.isabs(compiler) else shutil.which(compiler)
    if not candidate:
        raise ValueError("compiler not found: " + compiler)
    record = _fingerprint(candidate, allow_symlink=True)
    try:
        process = _exec_runner([record["path"], "--version"], timeout, env=_sanitized_env())
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("compiler --version failed: " + str(error)) from error
    if process.returncode:
        raise ValueError("compiler --version failed: " + (process.stderr.strip()[-300:] or record["path"]))
    lines = [line for line in process.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("compiler did not report a version")
    record["version"] = lines[0].strip()
    record["version_sha256"] = hashlib.sha256(process.stdout.encode("utf-8")).hexdigest()
    return record


def _dependencies(depfile: Path, cwd: Path, *, target: str = _DEP_TARGET) -> set[str]:
    """Parse a Clang/GCC Make depfile using GNU Make escaping for ``target``."""
    raw = depfile.read_text(encoding="utf-8").replace("\\\r\n", "").replace("\\\n", "")
    prefix = target + ":"
    rule_tail: str | None = None
    for line in raw.splitlines():
        if line.startswith(prefix):
            rule_tail = line[len(prefix):]
            break
    if rule_tail is None:
        raise ValueError(f"compiler did not emit a dependency rule for {target}")
    tokens: list[str] = []
    buf: list[str] = []
    i, n = 0, len(rule_tail)
    while i < n:
        ch = rule_tail[i]
        if ch == "\\":
            # GCC/Clang Make depfiles double backslashes ONLY immediately before space or '#'.
            j = i
            while j < n and rule_tail[j] == "\\":
                j += 1
            count = j - i
            if j < n and rule_tail[j] in (" ", "\t", "#"):
                buf.append("\\" * (count // 2))
                if count % 2 == 1:
                    buf.append(rule_tail[j])
                    i = j + 1
                else:
                    i = j
            else:
                buf.append("\\" * count)
                i = j
            continue
        if ch == "$" and i + 1 < n and rule_tail[i + 1] == "$":
            buf.append("$")
            i += 2
            continue
        if ch in (" ", "\t", "\r"):
            if buf:
                tokens.append("".join(buf))
                buf.clear()
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        tokens.append("".join(buf))
    return {str((cwd / item).resolve()) for item in tokens}


def _toolchain_prefixes(compiler_path: Path, timeout: float = 15.0) -> list[str]:
    prefixes = [*_SYSTEM_PREFIXES, str(compiler_path.parent), str(compiler_path.parent.parent)]
    env = _sanitized_env()
    try:
        proc = _exec_runner([str(compiler_path), "-print-resource-dir"], timeout, env=env)
        if proc.returncode == 0 and proc.stdout.strip():
            prefixes.append(str(Path(proc.stdout.strip()).resolve()))
    except (OSError, subprocess.SubprocessError):
        pass
    if sys.platform == "darwin":
        xcrun = shutil.which("xcrun")
        if xcrun:
            try:
                proc = _exec_runner([xcrun, "--show-sdk-path"], timeout, env=env)
                if proc.returncode == 0 and proc.stdout.strip():
                    prefixes.append(str(Path(proc.stdout.strip()).resolve()))
            except (OSError, subprocess.SubprocessError):
                pass
    return prefixes


def _system_dependency(path: Path, prefixes: list[str]) -> bool:
    for prefix in prefixes:
        try:
            path.relative_to(prefix)
            return True
        except ValueError:
            continue
    return False


def _run(argv: list[str], cwd: Path, environment: dict[str, str], log: Path, timeout: float) -> None:
    full_environment = _sanitized_env(environment)
    try:
        with log.open("wb") as output:
            process = subprocess.Popen(argv, cwd=cwd, env=full_environment, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                status = process.wait(timeout=timeout)
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    except subprocess.TimeoutExpired as error:
        raise ValueError("compilation timed out: " + " ".join(argv[:3])) from error
    if status:
        detail = ""
        try:
            lines = [line.strip() for line in log.read_text(errors="replace").splitlines() if "error:" in line]
            if lines:
                detail = ": " + " | ".join(lines[:2])[:400]
        except OSError:
            pass
        raise ValueError("compilation failed: " + str(log) + detail)


def _defined_symbols(artifact: Path, timeout: float) -> set[str] | None:
    nm = shutil.which("nm")
    if not nm:
        return None
    flags = ["-gU"] if sys.platform == "darwin" else ["-g", "--defined-only"]
    try:
        process = _exec_runner([nm, *flags, str(artifact)], timeout, env=_sanitized_env())
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"nm failed while inspecting {artifact.name}: {error}") from error
    if process.returncode:
        detail = process.stderr.strip()[-300:] or f"exit={process.returncode}"
        raise ValueError(f"nm failed while inspecting {artifact.name}: {detail}")
    symbols: set[str] = set()
    for line in process.stdout.splitlines():
        fields = line.split()
        # Defined entries are "<addr> <type> <name>" (type != U/u).
        if len(fields) >= 3 and fields[-2] not in ("U", "u"):
            symbols.add(fields[-1])
    return symbols


def _demangle_cpp_names(symbols: set[str], timeout: float) -> set[str]:
    mangled = sorted(s for s in symbols if s.startswith(("_Z", "__Z")))
    if not mangled:
        return set()
    demangler = shutil.which("c++filt") or shutil.which("llvm-cxxfilt")
    if not demangler:
        return set()
    abi_mangled = [s[1:] if s.startswith("__Z") else s for s in mangled]
    try:
        proc = subprocess.run(
            [demangler, "-n"], input="\n".join(abi_mangled) + "\n",
            capture_output=True, text=True, timeout=timeout, env=_sanitized_env(),
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if proc.returncode != 0:
        return set()
    names: set[str] = set()
    for line in proc.stdout.splitlines():
        base = line.strip().split("(", 1)[0].strip()
        if base:
            names.add(base)
            names.add(base.split("::")[-1])
    return names


def _entrypoint_defined(artifacts: list[Path], entrypoint: str, timeout: float) -> bool | None:
    any_checked = False
    all_symbols: set[str] = set()
    for artifact in artifacts:
        symbols = _defined_symbols(artifact, timeout)
        if symbols is None:
            continue
        any_checked = True
        if entrypoint in symbols or ("_" + entrypoint) in symbols:
            return True
        all_symbols.update(symbols)
    if not any_checked:
        return None
    if entrypoint in _demangle_cpp_names(all_symbols, timeout):
        return True
    return False


def _copy_into(source: Path, destination: Path, *, budget: list[int] | None = None) -> dict[str, Any]:
    """Single-pass, budget-bounded copy with pre-read regular-file and symlink checks."""
    st = source.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise ValueError("source-tree symlinks are unsupported: " + str(source))
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not a regular file: " + str(source))
    if st.st_size > MAX_BYTES:
        raise ValueError("file exceeds the provenance byte budget: " + str(source))
    if budget is not None and budget[0] + st.st_size > MAX_BYTES:
        raise ValueError("frozen tree exceeds the provenance byte budget")

    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    copied = 0
    remaining = MAX_BYTES - (budget[0] if budget is not None else 0)
    with source.open("rb") as incoming, destination.open("wb") as outgoing:
        while True:
            chunk = incoming.read(1024 * 1024)
            if not chunk:
                break
            copied += len(chunk)
            if copied > remaining:
                outgoing.close()
                destination.unlink(missing_ok=True)
                raise ValueError("frozen tree exceeds the provenance byte budget")
            digest.update(chunk)
            outgoing.write(chunk)
    sha = digest.hexdigest()
    if copied != st.st_size or _sha256(source) != sha:
        destination.unlink(missing_ok=True)
        raise ValueError("file changed while freezing: " + str(source))
    if budget is not None:
        budget[0] += copied
    return {"path": str(destination.resolve(strict=True)), "sha256": sha, "size": copied}


def _objects_digest(object_records: dict[str, dict[str, Any]]) -> str:
    canonical = [
        {"source": name, "sha256": object_records[name]["sha256"], "size": object_records[name]["size"]}
        for name in sorted(object_records)
    ]
    return hashlib.sha256(_json_bytes(canonical)).hexdigest()


def _discover_in_root_headers(
    root: Path, source_names: list[str], include_dirs: list[str],
    compiler_path: str, compile_flags: list[str], environment: dict[str, str],
    timeout: float,
) -> list[str]:
    """Run preprocessor depfile discovery (-M) on ``root`` so only included in-root headers are frozen."""
    prefixes = _toolchain_prefixes(Path(compiler_path))
    inc_flags = [f"-I{item}" for item in include_dirs]
    discovered: set[str] = set()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for idx, name in enumerate(source_names):
            depfile = tmp / f"discover_{idx}.d"
            log = tmp / f"discover_{idx}.log"
            argv = [
                compiler_path, *compile_flags, *inc_flags,
                "-M", "-MF", str(depfile), "-MT", _DEP_TARGET, name,
            ]
            _run(argv, root, environment, log, timeout)
            for entry in _dependencies(depfile, root):
                path = Path(entry)
                try:
                    rel = str(path.relative_to(root))
                except ValueError:
                    if not _system_dependency(path, prefixes):
                        raise ValueError("undeclared source dependency outside source_root: " + entry)
                    continue
                # Reject any symlink component along the discovered relative path inside root.
                _reject_symlinks_under(root, rel)
                discovered.add(rel)
    return sorted(discovered)


def _build(manifest: dict[str, Any], workspace: Path, destination: Path, *,
           timeout: float, environment: dict[str, str]) -> tuple[dict[str, dict[str, Any]], Path | None, list[Path], list[list[str]]]:
    """Compile every declared source in the frozen tree and optionally link one executable."""
    workspace = workspace.resolve(strict=True)
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    compiler = manifest["compiler"]["path"]
    mode = manifest["mode"]
    object_records: dict[str, dict[str, Any]] = {}
    object_paths: list[str] = []
    depfiles: list[Path] = []
    argv_log: list[list[str]] = []
    # Relative paths + prefix map keep .o artifacts bit-identical across workspaces.
    prefix_flags = ["-fdebug-compilation-dir=.", f"-ffile-prefix-map={workspace}=."]
    inc_flags = [f"-I{item}" for item in manifest["include_dirs"]]
    for name in manifest["sources"]:
        source = _reject_symlinks_under(workspace, name)
        obj_name = Path(name).stem + "-" + hashlib.sha256(name.encode()).hexdigest()[:8] + ".o"
        obj = destination / obj_name
        depfile = destination / (obj.stem + ".d")
        argv = [
            compiler, *manifest["compile_flags"], *prefix_flags, *inc_flags,
            "-MD", "-MF", str(depfile), "-MT", _DEP_TARGET,
            "-c", name, "-o", str(obj),
        ]
        _run(argv, workspace, environment, destination / (obj.stem + ".log"), timeout)
        if not obj.is_file() or not obj.stat().st_size:
            raise ValueError("compiler produced no object for " + name)
        os.utime(obj, (0, 0))
        dependencies = _dependencies(depfile, workspace)
        if str(source) not in dependencies:
            raise ValueError("compiler dependency rule omits source: " + name)
        object_records[name] = _fingerprint(obj, reject_hardlinks=True)
        object_paths.append(str(obj))
        depfiles.append(depfile)
        argv_log.append(argv)

    binary: Path | None = None
    if mode == "executable":
        binary = destination / "artifact"
        repro_link = ([f"-Wl,-oso_prefix,{destination}/", "-Wl,-reproducible"]
                      if sys.platform == "darwin" else [])
        link_inputs = [str(_reject_symlinks_under(workspace, item)) for item in manifest["link_inputs"]]
        link = [
            compiler, *_link_relevant_flags(manifest["compile_flags"]), *object_paths,
            *link_inputs, *manifest["link_flags"], *repro_link, "-o", str(binary),
        ]
        _run(link, workspace, environment, destination / "link.log", timeout)
        argv_log.append(link)
        if not binary.is_file() or not binary.stat().st_size:
            raise ValueError("linker produced no binary")
    return object_records, binary, depfiles, argv_log


def _dependency_records(workspace: Path, depfiles: list[Path], declared: dict[str, dict[str, Any]],
                        compiler_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split the depfile closure into copied sources and fingerprinted system headers."""
    workspace = workspace.resolve(strict=True)
    prefixes = _toolchain_prefixes(compiler_path)
    frozen: dict[str, dict[str, Any]] = {}
    system: dict[str, dict[str, Any]] = {}
    for depfile in depfiles:
        for entry in _dependencies(depfile, workspace):
            path = Path(entry)
            try:
                name = str(path.relative_to(workspace))
            except ValueError:
                if not _system_dependency(path, prefixes):
                    raise ValueError("undeclared source dependency: " + entry)
                system[entry] = _fingerprint(path, allow_symlink=True)
                continue
            if name not in declared:
                raise ValueError("undeclared workspace dependency: " + name)
            frozen[name] = declared[name]
    return [frozen[name] for name in sorted(frozen)], [system[name] for name in sorted(system)]


def _check_build_dependencies(workspace: Path, depfiles: list[Path], manifest: dict[str, Any],
                              *, extra_allowed: set[str] | None = None,
                              allow_toolchain_headers: bool = False) -> None:
    """Refuse any header outside the sealed workspace files and sealed system headers."""
    workspace = workspace.resolve(strict=True)
    allowed_workspace = {str((workspace / name).resolve()) for name in manifest["files"]}
    allowed_system = {record["path"] for record in manifest["system_dependencies"]}
    allowed = allowed_workspace | allowed_system | (extra_allowed or set())
    prefixes = _toolchain_prefixes(Path(manifest["compiler"]["path"])) if allow_toolchain_headers else []
    for depfile in depfiles:
        unsealed = _dependencies(depfile, workspace) - allowed
        if allow_toolchain_headers:
            unsealed = {entry for entry in unsealed if not _system_dependency(Path(entry), prefixes)}
        if unsealed:
            raise ValueError("candidate introduced unsealed dependencies: " + ", ".join(sorted(unsealed)[:4]))


@contextmanager
def _cleanup_on_failure(directory: Path):
    directory.mkdir(parents=True, exist_ok=False)
    try:
        yield directory
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def seal_compilation(recipe_path: str | Path, output: str | Path, *, timeout: float = 120.0) -> dict[str, Any]:
    """Freeze an explicit offline compilation and prove its own reproducibility.

    Paths in the recipe resolve from the recipe's directory. ``source_root``
    defaults to that directory. ``mode`` defaults to ``"objects"`` (compiles TUs
    without requiring ``main``) and also accepts ``"executable"``. Only declared
    sources, headers, link inputs, and depfile-discovered in-tree headers are
    frozen (unrelated files/symlinks under ``include_dirs`` are ignored).
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    raw_recipe = Path(recipe_path)
    if raw_recipe.is_symlink():
        raise ValueError("recipe symlinks are unsupported: " + str(recipe_path))
    recipe_path = raw_recipe.resolve(strict=True)
    recipe = _read_json(recipe_path)
    required = {"version", "compiler", "sources", "entrypoint", "compile_flags"}
    optional = {"source_root", "include_dirs", "headers", "link_flags", "link_inputs", "environment", "mode"}
    if not isinstance(recipe, dict) or not required <= recipe.keys() or recipe.keys() - required - optional:
        raise ValueError("invalid compilation recipe fields")
    if type(recipe["version"]) is not int or recipe["version"] != VERSION:
        raise ValueError("unsupported compilation recipe version")
    mode = recipe.get("mode", "objects")
    if mode not in ("objects", "executable"):
        raise ValueError("mode must be 'objects' or 'executable'")
    source_root_val = recipe.get("source_root", ".")
    if not isinstance(source_root_val, str) or not source_root_val:
        raise ValueError("source_root must be a non-empty string")
    raw_root = recipe_path.parent / source_root_val
    if raw_root.is_symlink():
        raise ValueError("source_root symlinks are unsupported")
    root = raw_root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("source_root is not a directory")
    raw_out = Path(output)
    if raw_out.is_symlink():
        raise ValueError("output symlinks are unsupported: " + str(output))
    output = raw_out.resolve()
    if output.is_relative_to(root):
        raise ValueError("provenance output must be outside the source tree")
    if output.exists():
        raise ValueError("provenance output already exists: " + str(output))
    sources = recipe["sources"]
    if not isinstance(sources, list) or not sources or any(not isinstance(item, str) or not item for item in sources):
        raise ValueError("sources must be a non-empty list of paths")
    entrypoint = recipe["entrypoint"]
    if not isinstance(entrypoint, str) or not _IDENTIFIER_RE.fullmatch(entrypoint):
        raise ValueError("entrypoint must be a C identifier")
    compile_flags = validate_flags(recipe["compile_flags"], "compile_flags", kind="compile")
    link_flags = validate_flags(recipe.get("link_flags", []), "link_flags", kind="link")
    include_dirs = recipe.get("include_dirs", [])
    if not isinstance(include_dirs, list) or any(not isinstance(item, str) or not item for item in include_dirs):
        raise ValueError("include_dirs must be a list of paths")
    headers = recipe.get("headers", [])
    if not isinstance(headers, list) or any(not isinstance(item, str) or not item for item in headers):
        raise ValueError("headers must be a list of paths")
    link_inputs = recipe.get("link_inputs", [])
    if not isinstance(link_inputs, list) or any(not isinstance(item, str) or not item for item in link_inputs):
        raise ValueError("link_inputs must be a list of paths")
    environment = _environment(recipe.get("environment"))

    source_paths: list[tuple[str, Path]] = []
    for item in sources:
        rel = _relative(root, item)
        resolved = root / rel
        if not stat.S_ISREG(resolved.lstat().st_mode):
            raise ValueError("source is not a regular file: " + item)
        if resolved.suffix not in _SOURCE_SUFFIXES:
            raise ValueError("unsupported source suffix: " + item)
        source_paths.append((rel, resolved))
    if len({rel for rel, _ in source_paths}) != len(source_paths):
        raise ValueError("duplicate source entries in recipe")

    include_paths: list[tuple[str, Path]] = []
    for item in include_dirs:
        rel = _relative(root, item)
        resolved = root / rel
        if not resolved.is_dir():
            raise ValueError("include_dir is not a directory: " + item)
        include_paths.append((rel, resolved))

    header_paths: list[tuple[str, Path]] = []
    for item in headers:
        rel = _relative(root, item)
        resolved = root / rel
        if not stat.S_ISREG(resolved.lstat().st_mode):
            raise ValueError("header is not a regular file: " + item)
        header_paths.append((rel, resolved))

    link_paths: list[tuple[str, Path]] = []
    for item in link_inputs:
        rel = _relative(root, item)
        resolved = root / rel
        if not stat.S_ISREG(resolved.lstat().st_mode):
            raise ValueError("link_input is not a regular file: " + item)
        link_paths.append((rel, resolved))

    compiler = _compiler_record(recipe["compiler"], timeout)
    discovered_rels = _discover_in_root_headers(
        root, [rel for rel, _ in source_paths], [rel for rel, _ in include_paths],
        compiler["path"], compile_flags, environment, timeout,
    )

    with _cleanup_on_failure(output):
        return _seal_into(
            output, root=root, mode=mode, compiler=compiler,
            source_paths=source_paths, include_paths=include_paths,
            header_paths=header_paths, discovered_rels=discovered_rels,
            link_paths=link_paths, compile_flags=compile_flags, link_flags=link_flags,
            environment=environment, entrypoint=entrypoint, timeout=timeout,
        )


def _seal_into(
    output: Path, *, root: Path, mode: str, compiler: dict[str, Any],
    source_paths: list[tuple[str, Path]], include_paths: list[tuple[str, Path]],
    header_paths: list[tuple[str, Path]], discovered_rels: list[str],
    link_paths: list[tuple[str, Path]], compile_flags: list[str], link_flags: list[str],
    environment: dict[str, str], entrypoint: str, timeout: float,
) -> dict[str, Any]:
    workspace = output / "source"
    workspace.mkdir()
    for rel, _ in include_paths:
        (workspace / rel).mkdir(parents=True, exist_ok=True)
    budget = [0]
    files: dict[str, dict[str, Any]] = {}
    for name, path in source_paths:
        files[name] = _copy_into(path, workspace / name, budget=budget)
    for name, path in header_paths:
        if name not in files:
            files[name] = _copy_into(path, workspace / name, budget=budget)
    for rel in discovered_rels:
        if rel in files:
            continue
        if len(files) >= MAX_FILES:
            raise ValueError(f"frozen tree exceeds file limit ({MAX_FILES})")
        files[rel] = _copy_into(root / rel, workspace / rel, budget=budget)
    link_records: list[dict[str, Any]] = []
    for name, path in link_paths:
        record = files.get(name) or _copy_into(path, workspace / name, budget=budget)
        link_records.append(record)
        files[name] = record

    manifest: dict[str, Any] = {
        "version": VERSION, "kind": KIND, "mode": mode, "source_root": str(root),
        "sources": [name for name, _ in source_paths],
        "include_dirs": [name for name, _ in include_paths],
        "link_inputs": [name for name, _ in link_paths],
        "compile_flags": compile_flags, "link_flags": link_flags,
        "environment": environment, "entrypoint": entrypoint,
        "compiler": compiler, "files": files, "link_input_records": link_records,
    }
    build_dir = output / "baseline"
    first_objs, first_bin, first_deps, first_argv = _build(
        manifest, workspace, build_dir, timeout=timeout, environment=environment)
    frozen, system = _dependency_records(workspace, first_deps, files, Path(compiler["path"]))
    for record in frozen:
        _verify_file(record, label="frozen dependency", reject_hardlinks=True)
    first_sha = _sha256(first_bin) if first_bin is not None else _objects_digest(first_objs)

    # Rebuild at the exact same directory path to verify bit-identical determinism.
    check_dir = output / "baseline-check"
    build_dir.rename(check_dir)
    second_objs, second_bin, _, second_argv = _build(
        manifest, workspace, build_dir, timeout=timeout, environment=environment)
    second_sha = _sha256(second_bin) if second_bin is not None else _objects_digest(second_objs)
    shutil.rmtree(check_dir)
    if first_sha != second_sha:
        raise ValueError("sealed compilation is not reproducible: two rebuilds differ")
    if first_argv != second_argv:
        raise ValueError("sealed compilation argv is not stable")
    for name, record in files.items():
        _verify_file(record, label="frozen file", reject_hardlinks=True, expected_path=workspace / name)

    check_targets = [second_bin] if second_bin is not None else [Path(r["path"]) for r in second_objs.values()]
    symbol = _entrypoint_defined(check_targets, entrypoint, timeout)
    if symbol is False:
        raise ValueError("baseline artifact does not define the declared entrypoint: " + entrypoint)

    manifest["baseline_objects"] = second_objs
    manifest["baseline"] = _fingerprint(second_bin, reject_hardlinks=True) if second_bin is not None else None
    manifest["baseline_sha256"] = second_sha
    manifest["system_dependencies"] = system
    manifest["frozen_dependencies"] = frozen
    manifest["build_argv"] = first_argv
    manifest["deterministic_rebuild"] = True
    manifest["entrypoint_symbol"] = "present" if symbol else "unavailable"
    manifest["limitations"] = [
        "The seal proves these inputs and this compiler produce this artifact; it does not prove correctness.",
        "Entrypoint presence checks defined global symbol names via nm (with C++ demangling when available), not call signatures or ABI.",
        "System headers, linked -l libraries, and the compiler binary are fingerprinted or host-resolved, not copied.",
        "SHA-256 self-seals detect accidental drift, not an attacker with write access to the sealed directory.",
    ]
    if symbol is None:
        manifest["limitations"].append("nm was unavailable; the entrypoint symbol was not verified.")
    return _write_sealed(output / "provenance.json", manifest)


def _check_no_extra_workspace_files(workspace: Path, declared_files: set[str]) -> None:
    """Reject any untracked regular file or symlink inside the sealed ``source/`` directory."""
    ws_resolved = workspace.resolve(strict=True)
    actual: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(ws_resolved, followlinks=False):
        cur = Path(dirpath)
        for dname in dirnames:
            if (cur / dname).is_symlink():
                raise ValueError("unexpected symlink directory in sealed workspace: " + str(cur / dname))
        for fname in filenames:
            fp = cur / fname
            if fp.is_symlink():
                raise ValueError("unexpected symlink in sealed workspace: " + str(fp))
            actual.add(str(fp.relative_to(ws_resolved)))
    extra = actual - declared_files
    if extra:
        raise ValueError("untracked file(s) in sealed workspace: " + ", ".join(sorted(extra)[:4]))


def verify_compilation(path: str | Path, *, timeout: float = 60.0) -> dict[str, Any]:
    """Re-hash every frozen input, baseline artifact and compiler identity without compiling."""
    raw_path = Path(path)
    manifest = _load_sealed(raw_path)
    prov_dir = raw_path.resolve(strict=True).parent
    workspace = prov_dir / "source"
    baseline_dir = prov_dir / "baseline"
    if workspace.is_symlink() or not workspace.is_dir():
        raise ValueError("sealed provenance workspace is missing or a symlink")
    if baseline_dir.is_symlink() or not baseline_dir.is_dir():
        raise ValueError("sealed provenance baseline directory is missing or a symlink")
    if manifest.get("version") != VERSION or manifest.get("kind") != KIND:
        raise ValueError("unsupported compilation provenance")
    required = {
        "mode", "source_root", "sources", "include_dirs", "link_inputs", "compile_flags", "link_flags",
        "environment", "entrypoint", "compiler", "files", "link_input_records", "baseline_objects",
        "baseline", "baseline_sha256", "system_dependencies", "frozen_dependencies", "build_argv",
        "deterministic_rebuild",
    }
    if not required <= manifest.keys():
        raise ValueError("compilation provenance is incomplete")
    if manifest["mode"] not in ("objects", "executable"):
        raise ValueError("unsupported compilation mode")
    if not isinstance(manifest["source_root"], str) or not manifest["source_root"]:
        raise ValueError("invalid compilation source_root")
    validate_flags(manifest["compile_flags"], "compile_flags", kind="compile")
    validate_flags(manifest["link_flags"], "link_flags", kind="link")
    _environment(manifest["environment"])
    if not isinstance(manifest["entrypoint"], str) or not _IDENTIFIER_RE.fullmatch(manifest["entrypoint"]):
        raise ValueError("invalid compilation entrypoint")
    build_argv = manifest["build_argv"]
    if (not isinstance(build_argv, list) or not build_argv
            or any(not isinstance(cmd, list) or not cmd or any(not isinstance(a, str) for a in cmd) for cmd in build_argv)):
        raise ValueError("invalid build_argv in compilation provenance")

    sources = manifest["sources"]
    if not isinstance(sources, list) or not sources or any(not isinstance(item, str) or not item for item in sources):
        raise ValueError("compilation provenance has invalid sources list")
    if len(set(sources)) != len(sources):
        raise ValueError("compilation provenance has duplicate source entries")
    for name in sources:
        resolved = _reject_symlinks_under(workspace, name)
        if resolved.suffix not in _SOURCE_SUFFIXES:
            raise ValueError("invalid source suffix in provenance: " + name)

    include_dirs = manifest["include_dirs"]
    if not isinstance(include_dirs, list) or any(not isinstance(item, str) or not item for item in include_dirs):
        raise ValueError("compilation provenance has invalid include_dirs")
    for inc in include_dirs:
        resolved_inc = _reject_symlinks_under(workspace, inc)
        if not resolved_inc.is_dir():
            raise ValueError("sealed include_dir is missing or not a directory: " + inc)

    link_inputs = manifest["link_inputs"]
    if not isinstance(link_inputs, list) or any(not isinstance(item, str) or not item for item in link_inputs):
        raise ValueError("compilation provenance has invalid link_inputs")
    link_records = manifest["link_input_records"]
    if not isinstance(link_records, list) or len(link_records) != len(link_inputs):
        raise ValueError("link_input_records does not match link_inputs")

    if not isinstance(manifest["files"], dict) or not manifest["files"]:
        raise ValueError("compilation provenance has no frozen files")
    file_records_by_path: dict[str, dict[str, Any]] = {}
    for name, record in manifest["files"].items():
        if not isinstance(name, str) or not name:
            raise ValueError("invalid frozen file name")
        expected = _reject_symlinks_under(workspace, name)
        _verify_file(record, label="frozen file", reject_hardlinks=True, expected_path=expected)
        file_records_by_path[record["path"]] = record
    _check_no_extra_workspace_files(workspace, set(manifest["files"]))
    for name in sources:
        if name not in manifest["files"]:
            raise ValueError("declared source missing from frozen files: " + name)
    for name, record in zip(link_inputs, link_records):
        expected = _reject_symlinks_under(workspace, name)
        _verify_file(record, label="link input", reject_hardlinks=True, expected_path=expected)
        if name not in manifest["files"] or manifest["files"][name] != record:
            raise ValueError("link_input_record diverges from frozen files: " + name)

    compiler = manifest["compiler"]
    if not isinstance(compiler, dict) or not {"path", "sha256", "size", "version", "version_sha256"} <= compiler.keys():
        raise ValueError("invalid compiler record")
    _verify_file({k: compiler[k] for k in ("path", "sha256", "size")}, label="compiler", allow_symlink=True)
    try:
        process = _exec_runner([compiler["path"], "--version"], timeout, env=_sanitized_env())
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError("compiler --version failed: " + str(error)) from error
    if process.returncode or hashlib.sha256(process.stdout.encode("utf-8")).hexdigest() != compiler["version_sha256"]:
        raise ValueError("compiler version output changed since sealing")

    if not isinstance(manifest["frozen_dependencies"], list) or not isinstance(manifest["system_dependencies"], list):
        raise ValueError("dependency lists must be arrays")
    for record in manifest["frozen_dependencies"]:
        _verify_file(record, label="frozen dependency", reject_hardlinks=True)
        if record["path"] not in file_records_by_path or file_records_by_path[record["path"]] != record:
            raise ValueError("frozen dependency is not in the sealed workspace files: " + record["path"])
    for record in manifest["system_dependencies"]:
        _verify_file(record, label="system dependency", allow_symlink=True)

    if not isinstance(manifest["baseline_objects"], dict) or set(manifest["baseline_objects"]) != set(sources):
        raise ValueError("baseline object map does not match declared sources")
    for name, record in manifest["baseline_objects"].items():
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError("invalid baseline object record")
        obj_path = Path(record["path"])
        if obj_path.is_symlink() or not obj_path.resolve(strict=True).is_relative_to(baseline_dir.resolve(strict=True)):
            raise ValueError("baseline object escapes provenance baseline directory: " + name)
        _verify_file(record, label="baseline object", reject_hardlinks=True)

    if manifest["mode"] == "executable":
        if not isinstance(manifest["baseline"], dict) or not isinstance(manifest["baseline"].get("path"), str):
            raise ValueError("executable provenance missing baseline binary record")
        bin_path = Path(manifest["baseline"]["path"])
        if bin_path.is_symlink() or not bin_path.resolve(strict=True).is_relative_to(baseline_dir.resolve(strict=True)):
            raise ValueError("baseline binary escapes provenance baseline directory")
        _verify_file(manifest["baseline"], label="baseline artifact", reject_hardlinks=True)
        if manifest["baseline"]["sha256"] != manifest["baseline_sha256"]:
            raise ValueError("baseline digest mismatch")
        check_targets = [bin_path]
    else:
        if manifest["baseline"] is not None:
            raise ValueError("objects mode cannot declare a linked baseline binary")
        if _objects_digest(manifest["baseline_objects"]) != manifest["baseline_sha256"]:
            raise ValueError("baseline objects digest mismatch")
        check_targets = [Path(r["path"]) for r in manifest["baseline_objects"].values()]
    symbol = _entrypoint_defined(check_targets, manifest["entrypoint"], timeout)
    if symbol is False:
        raise ValueError("baseline artifact does not define the declared entrypoint: " + manifest["entrypoint"])
    if manifest["deterministic_rebuild"] is not True:
        raise ValueError("provenance did not record a reproducible rebuild")
    return manifest


def _sealed_headers(manifest: dict[str, Any]) -> set[str]:
    """Files in the sealed closure that are neither translation units nor link inputs."""
    link_names = set(manifest.get("link_inputs") or [])
    return set(manifest["files"]) - set(manifest["sources"]) - link_names


def _match_sources(manifest: dict[str, Any], candidates: list[str | Path], root: Path,
                   *, targets: set[str] | None = None) -> dict[str, Path]:
    """Map candidate specs to sealed file keys (sources, or sources plus headers).

    Accepts either an explicit ``sealed_rel=candidate_path`` pair (supporting
    out-of-tree differently-named files and duplicate basenames across dirs) or
    a plain path matched by source-root-relative path or unique basename.
    """
    sealed = sorted(targets) if targets is not None else list(manifest["sources"])
    by_name: dict[str, list[str]] = {}
    for name in sealed:
        by_name.setdefault(Path(name).name, []).append(name)
    replacements: dict[str, Path] = {}
    for item in candidates:
        explicit_target: str | None = None
        if isinstance(item, str) and "=" in item and not Path(item).exists():
            left, right = item.split("=", 1)
            if left in sealed:
                explicit_target = left
                raw = Path(right)
            else:
                # Also allow unique basename on the left-hand side (e.g. `lz4hc.c=/tmp/cand_lz4hc.c`).
                matches = by_name.get(left, [])
                if len(matches) == 1:
                    explicit_target = matches[0]
                    raw = Path(right)
                else:
                    raise ValueError("explicit replacement target does not uniquely match a sealed file: " + left
                                     + " (sealed: " + ", ".join(sealed) + ")")
        else:
            raw = Path(item)
        if raw.is_symlink():
            raise ValueError("candidate source symlinks are unsupported: " + str(raw))
        path = raw.resolve(strict=True)
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError("candidate source is not a regular file: " + str(raw))
        if explicit_target is not None:
            name = explicit_target
        else:
            name = ""
            try:
                rel = str(path.relative_to(root))
                if rel in sealed:
                    name = rel
            except ValueError:
                pass
            if not name:
                matches = by_name.get(path.name, [])
                if len(matches) > 1:
                    raise ValueError(
                        f"ambiguous basename {path.name!r} matches multiple sealed sources ({', '.join(matches)}); "
                        f"use explicit 'sealed_rel=path' syntax"
                    )
                name = matches[0] if len(matches) == 1 else ""
        if name not in sealed:
            raise ValueError("candidate does not replace a sealed source or header: " + str(item)
                             + " (sealed: " + ", ".join(sealed)
                             + "; use 'sealed_rel=path' for differently named files)")
        if name in replacements:
            raise ValueError("duplicate candidate for sealed file: " + name)
        replacements[name] = path
    if not replacements:
        raise ValueError("no candidate sources supplied")
    return replacements


def verify_source_matches_sealed(manifest: dict[str, Any], sources: list[str | Path], *,
                                 require_identical: bool = False,
                                 require_complete: bool = False) -> dict[str, Path]:
    """Verify every source maps to a sealed source; optionally require identical content and full coverage."""
    root = Path(manifest["source_root"]).resolve()
    matched = _match_sources(manifest, sources, root)
    if require_complete and set(matched) != set(manifest["sources"]):
        missing = sorted(set(manifest["sources"]) - set(matched))
        raise ValueError("baseline sources omit sealed translation unit(s): " + ", ".join(missing))
    for name, path in matched.items():
        if require_identical and _sha256(path) != manifest["files"][name]["sha256"]:
            raise ValueError(f"baseline source differs from sealed compilation: {name}")
    return matched


def prepare_candidate(provenance_path: str | Path, candidates: list[str | Path],
                      output: str | Path, *, timeout: float = 120.0) -> dict[str, Any]:
    """Rebuild the sealed baseline, then substitute declared sources or headers and rebuild."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    raw_prov = Path(provenance_path)
    if raw_prov.is_symlink():
        raise ValueError("provenance symlinks are unsupported: " + str(provenance_path))
    provenance_path = raw_prov.resolve(strict=True)
    manifest = verify_compilation(provenance_path, timeout=timeout)
    source_root = Path(manifest["source_root"]).resolve()
    raw_out = Path(output)
    if raw_out.is_symlink():
        raise ValueError("candidate output symlinks are unsupported: " + str(output))
    output = raw_out.resolve()
    if output.is_relative_to(provenance_path.parent):
        raise ValueError("candidate output must not modify the sealed provenance tree")
    if output.exists():
        raise ValueError("candidate output already exists: " + str(output))
    header_names = _sealed_headers(manifest)
    replacements = _match_sources(
        manifest, candidates, source_root,
        targets=set(manifest["sources"]) | header_names,
    )
    candidate_records = {name: _fingerprint(path) for name, path in replacements.items()}

    with _cleanup_on_failure(output):
        return _prepare_candidate_into(
            output, provenance_path=provenance_path, manifest=manifest,
            replacements=replacements, candidate_records=candidate_records,
            timeout=timeout,
        )


def _prepare_candidate_into(
    output: Path, *, provenance_path: Path, manifest: dict[str, Any],
    replacements: dict[str, Path], candidate_records: dict[str, dict[str, Any]],
    timeout: float,
) -> dict[str, Any]:
    workspace = output / "source"
    workspace.mkdir()
    for inc in manifest["include_dirs"]:
        (workspace / inc).mkdir(parents=True, exist_ok=True)
    budget = [0]
    files: dict[str, dict[str, Any]] = {}
    for name, record in manifest["files"].items():
        files[name] = _copy_into(Path(record["path"]), workspace / name, budget=budget)

    # Step 1: Rebuild the unmodified sealed baseline BEFORE substituting candidate files.
    base_objs, base_bin, base_deps, base_argv = _build(
        manifest, workspace, output / "baseline", timeout=timeout, environment=manifest["environment"])
    _check_build_dependencies(workspace, base_deps, manifest)
    base_sha = _sha256(base_bin) if base_bin is not None else _objects_digest(base_objs)
    if base_sha != manifest["baseline_sha256"]:
        raise ValueError("sealed baseline does not reproduce from its own frozen tree")

    # Step 2: Substitute candidate sources and rebuild under the exact same recipe.
    changed: list[dict[str, Any]] = []
    for name, path in sorted(replacements.items()):
        replacement = _copy_into(path, workspace / name, budget=budget)
        if replacement["sha256"] != candidate_records[name]["sha256"]:
            raise ValueError("candidate source changed while freezing: " + name)
        files[name] = replacement
        if replacement["sha256"] != manifest["files"][name]["sha256"]:
            record = {"source": name, "baseline_sha256": manifest["files"][name]["sha256"],
                      "candidate_sha256": replacement["sha256"]}
            if name not in manifest["sources"]:
                record["kind"] = "header"
            changed.append(record)
    if not changed:
        raise ValueError("candidate sources are identical to the sealed baseline")

    cand_objs, cand_bin, cand_deps, cand_argv = _build(
        manifest, workspace, output / "candidate", timeout=timeout, environment=manifest["environment"])
    _check_build_dependencies(workspace, cand_deps, manifest)

    # Step 3: Detect concurrent edits to provenance or workspace inputs during either build.
    verify_compilation(provenance_path, timeout=timeout)
    for name, record in files.items():
        _verify_file(record, label="candidate workspace file", reject_hardlinks=True,
                     expected_path=workspace / name)

    check_targets = [cand_bin] if cand_bin is not None else [Path(r["path"]) for r in cand_objs.values()]
    symbol = _entrypoint_defined(check_targets, manifest["entrypoint"], timeout)
    if symbol is False:
        raise ValueError("candidate artifact does not define the declared entrypoint: " + manifest["entrypoint"])

    cand_sha = _sha256(cand_bin) if cand_bin is not None else _objects_digest(cand_objs)
    proof: dict[str, Any] = {
        "version": VERSION, "kind": CANDIDATE_KIND, "mode": manifest["mode"],
        "entrypoint": manifest["entrypoint"], "compiler": manifest["compiler"],
        "compile_flags": manifest["compile_flags"], "link_flags": manifest["link_flags"],
        "environment": manifest["environment"],
        "baseline_sha256": manifest["baseline_sha256"],
        "candidate_sha256": cand_sha,
        "baseline_objects": base_objs,
        "baseline": _fingerprint(base_bin, reject_hardlinks=True) if base_bin is not None else None,
        "candidate_objects": cand_objs,
        "candidate": _fingerprint(cand_bin, reject_hardlinks=True) if cand_bin is not None else None,
        "changed_sources": changed, "files": files,
        "provenance": _fingerprint(provenance_path),
        "baseline_argv": base_argv, "build_argv": cand_argv,
        "entrypoint_symbol": "present" if symbol else "unavailable",
        "limitations": [
            "A candidate proof is not a correctness or speedup result; run sequence replay and ABBA.",
            "Entrypoint presence checks defined global symbol names via nm, not ABI compatibility.",
        ],
    }
    if symbol is None:
        proof["limitations"].append("nm was unavailable; the entrypoint symbol was not verified.")
    return _write_sealed(output / "candidate.json", proof)


def verify_candidate(path: str | Path, *, timeout: float = 60.0) -> dict[str, Any]:
    """Re-verify a candidate proof, its frozen sources, recipe equality, artifacts and sealed provenance."""
    raw_path = Path(path)
    proof = _load_sealed(raw_path)
    proof_dir = raw_path.resolve(strict=True).parent
    workspace = proof_dir / "source"
    base_dir = proof_dir / "baseline"
    cand_dir = proof_dir / "candidate"
    for d, label in ((workspace, "workspace"), (base_dir, "baseline dir"), (cand_dir, "candidate dir")):
        if d.is_symlink() or not d.is_dir():
            raise ValueError(f"candidate proof {label} is missing or a symlink")
    if proof.get("version") != VERSION or proof.get("kind") != CANDIDATE_KIND:
        raise ValueError("unsupported candidate proof")
    required = {
        "mode", "entrypoint", "compiler", "compile_flags", "link_flags", "environment",
        "baseline_sha256", "candidate_sha256", "baseline_objects", "baseline",
        "candidate_objects", "candidate", "changed_sources", "files", "provenance", "build_argv",
    }
    if not required <= proof.keys():
        raise ValueError("candidate proof is incomplete")
    if proof["mode"] not in ("objects", "executable"):
        raise ValueError("unsupported candidate mode")

    _verify_file(proof["provenance"], label="sealed provenance")
    sealed = verify_compilation(proof["provenance"]["path"], timeout=timeout)
    if sealed["baseline_sha256"] != proof["baseline_sha256"]:
        raise ValueError("candidate proof references a different sealed baseline")
    if (sealed["mode"] != proof["mode"] or sealed["entrypoint"] != proof["entrypoint"]
            or sealed["compiler"] != proof["compiler"]
            or sealed["compile_flags"] != proof["compile_flags"]
            or sealed["link_flags"] != proof["link_flags"]
            or sealed["environment"] != proof["environment"]):
        raise ValueError("candidate proof recipe diverges from sealed provenance")

    if not isinstance(proof["files"], dict) or set(proof["files"]) != set(sealed["files"]):
        raise ValueError("candidate proof files do not match sealed file set")
    for name, record in proof["files"].items():
        expected = _reject_symlinks_under(workspace, name)
        _verify_file(record, label="candidate source", reject_hardlinks=True, expected_path=expected)
    _check_no_extra_workspace_files(workspace, set(proof["files"]))

    if not isinstance(proof["changed_sources"], list) or not proof["changed_sources"]:
        raise ValueError("candidate proof records no changed source")
    header_names = _sealed_headers(sealed)
    changed_names: set[str] = set()
    for row in proof["changed_sources"]:
        if not isinstance(row, dict) or not {"source", "baseline_sha256", "candidate_sha256"} <= set(row) \
                or set(row) - {"source", "baseline_sha256", "candidate_sha256", "kind"}:
            raise ValueError("invalid changed-source record")
        src_name = row["source"]
        kind = row.get("kind", "source")
        if kind not in ("source", "header"):
            raise ValueError("invalid changed-file kind: " + repr(kind))
        allowed = sealed["sources"] if kind == "source" else header_names
        if src_name not in allowed or src_name in changed_names:
            raise ValueError("changed_sources must list unique declared sealed files: " + repr(src_name))
        changed_names.add(src_name)
        if row["baseline_sha256"] != sealed["files"][src_name]["sha256"]:
            raise ValueError("changed_sources baseline_sha256 diverges from sealed source: " + src_name)
        if row["candidate_sha256"] == row["baseline_sha256"]:
            raise ValueError("changed_sources entry did not change source: " + src_name)
        if proof["files"][src_name]["sha256"] != row["candidate_sha256"]:
            raise ValueError("candidate source record does not match its frozen file: " + src_name)
    for name in sealed["files"]:
        if name not in changed_names and proof["files"][name]["sha256"] != sealed["files"][name]["sha256"]:
            raise ValueError("unchanged file in candidate proof diverges from sealed tree: " + name)

    if (not isinstance(proof["baseline_objects"], dict) or set(proof["baseline_objects"]) != set(sealed["sources"])
            or not isinstance(proof["candidate_objects"], dict) or set(proof["candidate_objects"]) != set(sealed["sources"])):
        raise ValueError("candidate proof object maps do not match declared sealed sources")
    for name, record in proof["baseline_objects"].items():
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError("invalid baseline object record: " + name)
        obj_p = Path(record["path"])
        if obj_p.is_symlink() or not obj_p.resolve(strict=True).is_relative_to(base_dir.resolve(strict=True)):
            raise ValueError("baseline object escapes candidate proof baseline directory: " + name)
        _verify_file(record, label="baseline object", reject_hardlinks=True)
        if record["sha256"] != sealed["baseline_objects"][name]["sha256"]:
            raise ValueError("candidate proof baseline object diverges from sealed baseline object: " + name)
    for name, record in proof["candidate_objects"].items():
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError("invalid candidate object record: " + name)
        obj_p = Path(record["path"])
        if obj_p.is_symlink() or not obj_p.resolve(strict=True).is_relative_to(cand_dir.resolve(strict=True)):
            raise ValueError("candidate object escapes candidate proof candidate directory: " + name)
        _verify_file(record, label="candidate object", reject_hardlinks=True)

    if proof["mode"] == "executable":
        for rec_key, parent_dir, label in (("baseline", base_dir, "baseline artifact"),
                                           ("candidate", cand_dir, "candidate artifact")):
            rec = proof[rec_key]
            if not isinstance(rec, dict) or not isinstance(rec.get("path"), str):
                raise ValueError(f"missing {label} record")
            p = Path(rec["path"])
            if p.is_symlink() or not p.resolve(strict=True).is_relative_to(parent_dir.resolve(strict=True)):
                raise ValueError(f"{label} escapes proof directory")
            _verify_file(rec, label=label, reject_hardlinks=True)
        if proof["baseline"]["sha256"] != proof["baseline_sha256"]:
            raise ValueError("candidate proof baseline identity mismatch")
        if proof["candidate"]["sha256"] != proof["candidate_sha256"]:
            raise ValueError("candidate proof artifact identity mismatch")
        check_targets = [Path(proof["candidate"]["path"])]
    else:
        if proof["baseline"] is not None or proof["candidate"] is not None:
            raise ValueError("objects-mode proof cannot declare linked binaries")
        if _objects_digest(proof["baseline_objects"]) != proof["baseline_sha256"]:
            raise ValueError("candidate proof baseline objects digest mismatch")
        if _objects_digest(proof["candidate_objects"]) != proof["candidate_sha256"]:
            raise ValueError("candidate proof candidate objects digest mismatch")
        check_targets = [Path(r["path"]) for r in proof["candidate_objects"].values()]

    symbol = _entrypoint_defined(check_targets, proof["entrypoint"], timeout)
    if symbol is False:
        raise ValueError("candidate artifact does not define the declared entrypoint")
    return proof
