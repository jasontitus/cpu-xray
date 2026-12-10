"""Reproducible C/C++ call sequences: record once at a declared API boundary, replay per candidate.

A sequence is a list of calls with frozen input bytes, expected return values and
per-call output digests (FNV-1a-64 matching ``diff_tester`` plus SHA-256). It is
*not* a process or instruction replay: a candidate executes different instructions
by definition. State is reconstructed by re-executing declared handle initializers
and resets, never by snapshotting pointers.

Replay rules carried over from metal-xray's dispatch capture and capture_benchmark:

  - ``complete`` is only true after a recording pass (``-DCPU_XRAY_RECORD``) closed
    cleanly (and passed 2-pass reset reproducibility when ``reset != "never"``);
  - every input artifact, the recorded ``trace.jsonl``, and any bound compilation
    provenance are verified before execution;
  - unique inputs are content-addressed and staged once into a private ``0700``
    directory (re-hashed after timing), keeping scalar SHA-256 out of timed
    ``iters`` PMU counters while still using ``openat(O_NOFOLLOW | O_NONBLOCK)``
    and full SHA-256 verification in ``verify`` mode;
  - generated drivers use a compact data-driven step table + ``switch`` dispatch
    so thousands of steps compile in sub-second time without overflowing L1I;
  - structured evidence rides on a private inherited FD (>= 3) with a per-run
    128-bit nonce and completion sentinel so library stdout noise cannot corrupt
    rows; candidate C/C++ code runs in-process and is trusted local code, not
    sandboxed against deliberate cheating;
  - repeated replay is correctness evidence; timing is a separate equal-work A/A
    run and never a production workload claim.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from typing import Any

from .compilation import (
    _fingerprint, _load_sealed, _read_json, _read_json_text, _reject_symlinks_under,
    _sanitized_env, _sha256, _verify_file, _write_sealed,
    validate_flags, verify_compilation, verify_source_matches_sealed,
)
from .diff_tester import _edge_corpora
from .profiler import run_abba_comparison

KIND = "cpu_call_sequence"
VERSION = 1
MAX_BYTES = 512 * 1024 * 1024
MAX_STEPS = 4096
MAX_HANDLES = 16
MAX_CAPACITY = 256 * 1024 * 1024
MAX_REPS = 2**31 - 1
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_HEADER = re.compile(r"(?:<[A-Za-z0-9_.+-][A-Za-z0-9_./+-]*>|[A-Za-z0-9_.+-][A-Za-z0-9_./+-]*)")
_HEX16 = re.compile(r"[0-9a-f]{16}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_INJECTION = (";", "{", "}", "#", "\n", "\r", "/*", "*/", "//", "<%", "%>", "%:", "??")
_RESERVED = {
    "RET", "main", "argc", "argv", "mode", "root", "reps", "pass", "pass_index",
    "r", "si", "st", "verify", "verify_guard", "step", "name", "cap", "backing",
    "ev_fd", "nonce",
}
_STANDARD_LIMITATIONS = [
    "Isolated sequence replay, not production latency, throughput, or system scheduling.",
    "Replay reconstructs state from declared handle init/reset expressions; untracked globals, TLS, and heap writes outside the declared boundary are not covered.",
    "Timed iterations do not re-verify per-step digests or guard canaries; correctness and timing are separate passes.",
    "Single-threaded serialized by contract; concurrent thread interleavings are not reproduced.",
    "Candidate C/C++ code executes in-process with the harness and is trusted local code, not sandboxed against deliberate cheating.",
]

# Compact FIPS 180-4 SHA-256 embedded in the generated C driver for -DCPU_XRAY_RECORD
# and verify mode (skipped inside timed iters to prevent PMU dilution).
_C_SHA256 = r"""
typedef struct { uint32_t h[8]; uint64_t total; uint8_t buf[64]; size_t used; } cpu_xray_sha256_ctx;
static const uint32_t cpu_xray_sha256_k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};
static inline uint32_t cpu_xray_rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }
static void cpu_xray_sha256_block(cpu_xray_sha256_ctx *c, const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i*4] << 24) | ((uint32_t)b[i*4+1] << 16) | ((uint32_t)b[i*4+2] << 8) | b[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = cpu_xray_rotr(w[i-15], 7) ^ cpu_xray_rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = cpu_xray_rotr(w[i-2], 17) ^ cpu_xray_rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0],b0=c->h[1],c0=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = cpu_xray_rotr(e, 6) ^ cpu_xray_rotr(e, 11) ^ cpu_xray_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + cpu_xray_sha256_k[i] + w[i];
        uint32_t S0 = cpu_xray_rotr(a, 2) ^ cpu_xray_rotr(a, 13) ^ cpu_xray_rotr(a, 22);
        uint32_t maj = (a & b0) ^ (a & c0) ^ (b0 & c0);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c0; c0 = b0; b0 = a; a = t1 + t2;
    }
    c->h[0]+=a; c->h[1]+=b0; c->h[2]+=c0; c->h[3]+=d; c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=h;
}
static void cpu_xray_sha256_hex(const uint8_t *p, size_t n, char out[65]) {
    cpu_xray_sha256_ctx c;
    c.h[0]=0x6a09e667u; c.h[1]=0xbb67ae85u; c.h[2]=0x3c6ef372u; c.h[3]=0xa54ff53au;
    c.h[4]=0x510e527fu; c.h[5]=0x9b05688cu; c.h[6]=0x1f83d9abu; c.h[7]=0x5be0cd19u;
    c.total = (uint64_t)n; c.used = 0;
    while (n >= 64) { cpu_xray_sha256_block(&c, p); p += 64; n -= 64; }
    if (n) { memcpy(c.buf, p, n); c.used = n; }
    c.buf[c.used++] = 0x80;
    if (c.used > 56) { memset(c.buf + c.used, 0, 64 - c.used); cpu_xray_sha256_block(&c, c.buf); c.used = 0; }
    memset(c.buf + c.used, 0, 56 - c.used);
    uint64_t bits = c.total * 8ULL;
    for (int i = 0; i < 8; i++) c.buf[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    cpu_xray_sha256_block(&c, c.buf);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) out[i * 8 + j] = hex[(c.h[i] >> (28 - j * 4)) & 0xFu];
    }
    out[64] = '\0';
}
""".strip()

# Safe openat component-by-component loader: blocks intermediate/leaf symlinks and FIFO hangs.
_C_LOADER = r"""
static int cpu_xray_open_rel(const char *root, const char *rel) {
    int dirfd = open(root, O_RDONLY | O_DIRECTORY);
    if (dirfd < 0) return -1;
    const char *p = rel;
    while (*p) {
        while (*p == '/') p++;
        const char *slash = strchr(p, '/');
        if (!slash) {
            int fd = openat(dirfd, p, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
            close(dirfd);
            return fd;
        }
        size_t len = (size_t)(slash - p);
        if (len == 0 || len >= 256 || (len == 2 && p[0] == '.' && p[1] == '.')) { close(dirfd); return -1; }
        char comp[256];
        memcpy(comp, p, len);
        comp[len] = '\0';
        int next = openat(dirfd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        close(dirfd);
        if (next < 0) return -1;
        dirfd = next;
        p = slash + 1;
    }
    close(dirfd);
    return -1;
}
static uint8_t *cpu_xray_load(const char *root, const char *rel, size_t expected, const char *expected_sha, int verify_sha) {
    int fd = cpu_xray_open_rel(root, rel);
    if (fd < 0) { fprintf(stderr, "SEQUENCE_INPUT_OPEN_FAILED %s\n", rel); exit(3); }
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd); fprintf(stderr, "SEQUENCE_INPUT_OPEN_FAILED %s\n", rel); exit(3);
    }
    if ((uint64_t)st.st_size != (uint64_t)expected) {
        close(fd); fprintf(stderr, "SEQUENCE_INPUT_SIZE_MISMATCH %s\n", rel); exit(5);
    }
    uint8_t *buf = (uint8_t *)malloc(expected ? expected : 1);
    if (!buf) { close(fd); fprintf(stderr, "SEQUENCE_ALLOC_FAILED\n"); exit(4); }
    size_t got = 0;
    while (got < expected) {
        ssize_t n = read(fd, buf + got, expected - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            free(buf); close(fd); fprintf(stderr, "SEQUENCE_INPUT_OPEN_FAILED %s\n", rel); exit(3);
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    uint8_t extra_byte = 0;
    ssize_t extra = read(fd, &extra_byte, 1);
    close(fd);
    if (got != expected || extra != 0) {
        free(buf); fprintf(stderr, "SEQUENCE_INPUT_SIZE_MISMATCH %s\n", rel); exit(5);
    }
    if (verify_sha) {
        char got_sha[65];
        cpu_xray_sha256_hex(buf, expected, got_sha);
        if (strcmp(got_sha, expected_sha) != 0) {
            free(buf); fprintf(stderr, "SEQUENCE_INPUT_SHA_MISMATCH %s\n", rel); exit(5);
        }
    }
    return buf;
}
""".strip()


class SequenceResult:
    def __init__(self, *, ok: bool, mode: str, sequence: dict[str, Any] | None = None,
                 parity_passed: bool | None = None, correctness_eligible: bool = False,
                 steps: list[dict[str, Any]] | None = None, abba_result: Any = None,
                 error: str | None = None, bug_category: str = "NONE",
                 work: dict[str, int] | None = None, limitations: list[str] | None = None,
                 compilation: dict[str, Any] | None = None,
                 oracle_coverage: dict[str, Any] | None = None,
                 reset_policy: dict[str, Any] | None = None,
                 coverage_declaration: dict[str, Any] | None = None,
                 trace_path: str | None = None) -> None:
        self.ok = ok
        self.mode = mode
        self.sequence = sequence
        self.parity_passed = parity_passed
        self.correctness_eligible = correctness_eligible
        self.steps = steps or []
        self.abba_result = abba_result
        self.error = error
        self.bug_category = bug_category
        self.work = work or {}
        self.limitations = limitations or list(_STANDARD_LIMITATIONS)
        self.compilation = compilation
        self.oracle_coverage = oracle_coverage or {}
        self.reset_policy = reset_policy or {}
        self.coverage_declaration = coverage_declaration or {}
        self.trace_path = trace_path
        self.timing_scope = "isolated_sequence_replay_not_production_timing"

    def to_dict(self) -> dict[str, Any]:
        abba = self.abba_result
        if abba is not None and hasattr(abba, "to_dict"):
            abba = abba.to_dict()
        return {
            "ok": self.ok, "mode": self.mode, "sequence": self.sequence,
            "parity_passed": self.parity_passed,
            "correctness_eligible": self.correctness_eligible,
            "steps": self.steps, "abba_result": abba, "error": self.error,
            "bug_category": self.bug_category, "work": self.work,
            "limitations": self.limitations, "compilation": self.compilation,
            "oracle_coverage": self.oracle_coverage, "reset_policy": self.reset_policy,
            "coverage_declaration": self.coverage_declaration,
            "trace_path": self.trace_path, "timing_scope": self.timing_scope,
        }


def _object(value: Any, keys: set[str], name: str, *, optional: set[str] | None = None) -> dict[str, Any]:
    allowed = keys | (optional or set())
    if not isinstance(value, dict) or not keys <= value.keys() or value.keys() - allowed:
        raise ValueError(f"{name} fields mismatch (required: {', '.join(sorted(keys))})")
    return value


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must be a C identifier")
    if value in _RESERVED or value.startswith("cpu_xray_"):
        raise ValueError(f"{name} is reserved by the generated driver")
    return value


def _count(value: Any, name: str, *, minimum: int = 0, maximum: int = 2**31 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _digest(value: Any, name: str) -> dict[str, Any]:
    value = _object(value, {"size", "fnv1a64", "sha256"}, name)
    _count(value["size"], name + ".size")
    if not isinstance(value["fnv1a64"], str) or not _HEX16.fullmatch(value["fnv1a64"]):
        raise ValueError(name + ".fnv1a64 must be 16 lowercase hex digits")
    if not isinstance(value["sha256"], str) or not _HEX64.fullmatch(value["sha256"]):
        raise ValueError(name + ".sha256 must be 64 lowercase hex digits")
    return value


def _contained(root: Path, name: Any, *, reject_hardlinks: bool = False) -> Path:
    if not isinstance(name, str) or not name:
        raise ValueError("sequence artifact paths must be relative and contained: " + repr(name))
    path = _reject_symlinks_under(root, name)
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("sequence artifact is not a regular file: " + name)
    if reject_hardlinks and st.st_nlink > 1:
        raise ValueError("hardlinked sequence artifact is unsupported: " + name)
    return path


def _expression(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(name + " must be a non-empty expression")
    for token in _INJECTION:
        if token in value:
            raise ValueError(f"{name} must be one C expression without {token!r}")
    if "cpu_xray_" in value or "CPU_XRAY_" in value:
        raise ValueError(f"{name} must not reference reserved cpu_xray_ symbols")
    return value.strip()


def _declaration(value: Any, name: str, handle: str) -> str:
    if not isinstance(value, str) or not value.strip().endswith(";") or "\x00" in value:
        raise ValueError(name + " must be a single-line declaration ending in ';'")
    if not re.search(rf"\b{re.escape(handle)}\b", value):
        raise ValueError(name + " must declare " + handle)
    for token in ("#", "{", "}", "/*", "*/", "//", "<%", "%>", "%:", "??", "\n", "\r", ","):
        if token in value:
            raise ValueError(f"{name} must not contain {token!r}")
    if "cpu_xray_" in value or "CPU_XRAY_" in value:
        raise ValueError(f"{name} must not reference reserved cpu_xray_ symbols")
    if value.strip().count(";") != 1:
        raise ValueError(name + " must be a single declaration statement")
    return value.strip()


def _work(value: Any) -> dict[str, int]:
    value = _object(value, {"bytes_per_operation", "operations"}, "step.work")
    _count(value["bytes_per_operation"], "work.bytes_per_operation")
    _count(value["operations"], "work.operations", minimum=1)
    return value


def _sequence_work(sequence: dict[str, Any], *, timed_only: bool = False) -> dict[str, int]:
    steps = [s for s in sequence["steps"] if (not timed_only or s.get("timed", True))]
    total_bytes = sum(step["work"]["bytes_per_operation"] * step["work"]["operations"] for step in steps)
    total_operations = sum(step["work"]["operations"] for step in steps)
    return {"bytes_per_operation": total_bytes, "operations": total_operations}


def _resolve_sequence_path(path: str | Path) -> tuple[Path, Path | None]:
    """Resolve a bundle dir, ``sequence.json``, or sibling ``trace.jsonl`` without following symlinks."""
    raw = Path(path)
    if raw.is_symlink():
        raise ValueError("sequence manifest symlinks are unsupported: " + str(path))
    resolved = raw.resolve(strict=True)
    if resolved.is_dir():
        manifest = resolved / "sequence.json"
        if manifest.is_symlink():
            raise ValueError("sequence manifest symlinks are unsupported: " + str(manifest))
        return manifest.resolve(strict=True), None
    if resolved.suffix == ".jsonl":
        sibling = resolved.parent / "sequence.json"
        if sibling.is_symlink():
            raise ValueError("sequence manifest symlinks are unsupported: " + str(sibling))
        if not sibling.is_file():
            raise ValueError("unsealed trace.jsonl cannot be replayed without its sealed sequence.json")
        return sibling.resolve(strict=True), resolved
    return resolved, None


def _validate_trace_consistency(trace_file: Path, sequence: dict[str, Any]) -> None:
    """Verify every line of recorded trace.jsonl matches the sealed sequence steps."""
    lines = [line for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != len(sequence["steps"]):
        raise ValueError("recorded trace.jsonl row count does not match sealed steps")
    for step, line in zip(sequence["steps"], lines):
        try:
            row = _read_json_text(line)
        except ValueError as error:
            raise ValueError("malformed trace.jsonl line: " + str(error)) from error
        if not isinstance(row, dict):
            raise ValueError("trace.jsonl entry must be an object")
        expected = step["expected"]
        if (row.get("step") != step["index"]
                or row.get("fn") != sequence["entrypoint"]
                or row.get("args") != step["call"]
                or row.get("ret") != expected["ret"]
                or row.get("work") != step["work"]):
            raise ValueError(f"trace.jsonl diverges from sealed step {step['index']}")
        expected_in = {item["name"]: item["sha256"] for item in step["inputs"]}
        expected_out_sha = {name: dig["sha256"] for name, dig in expected["outputs"].items()}
        expected_out_fnv = {name: dig["fnv1a64"] for name, dig in expected["outputs"].items()}
        expected_out_size = {name: dig["size"] for name, dig in expected["outputs"].items()}
        if (row.get("in_sha") != expected_in or row.get("out_sha") != expected_out_sha
                or row.get("out_fnv1a64") != expected_out_fnv or row.get("out_size") != expected_out_size):
            raise ValueError(f"trace.jsonl digests diverge from sealed step {step['index']}")


def validate_sequence(path: str | Path, *, require_expected: bool = True) -> tuple[dict[str, Any], Path]:
    """Validate a sequence bundle (sealed) or recording spec (unsealed) before execution."""
    source, requested_trace = _resolve_sequence_path(path)
    root = source.parent
    sequence = _load_sealed(source) if require_expected else _read_json(source)
    if not isinstance(sequence, dict):
        raise ValueError("sequence document must be an object")
    if sequence.get("version") != VERSION or sequence.get("kind") != KIND:
        raise ValueError("unsupported sequence format")
    required = {"version", "kind", "scope", "entrypoint", "includes", "handles", "steps", "limitations"}
    optional = {"complete", "seal", "compilation", "trace"}
    if require_expected:
        required = required | {"complete", "seal"}
    if not required <= sequence.keys() or sequence.keys() - (required | optional):
        raise ValueError("sequence is incomplete or has unknown fields")
    if require_expected and sequence["complete"] is not True:
        raise ValueError("sequence recording did not close cleanly")
    if not require_expected and "complete" in sequence and type(sequence["complete"]) is not bool:
        raise ValueError("sequence.complete must be boolean")

    scope = _object(sequence["scope"],
                    {"boundary", "scheduling", "oracle", "reset", "idempotent", "coverage"}, "scope")
    if scope["boundary"] != "c_api":
        raise ValueError("unsupported sequence boundary")
    if scope["scheduling"] != "single_threaded_serialized":
        raise ValueError("unsupported sequence scheduling contract")
    if scope["oracle"] != "per-step":
        raise ValueError("only per-step oracles are supported; they are the checkpoint contract")
    if scope["reset"] not in ("before_sample", "before_step", "never"):
        raise ValueError("unsupported sequence reset policy")
    if type(scope["idempotent"]) is not bool:
        raise ValueError("scope.idempotent must be boolean")
    if scope["reset"] == "never" and scope["idempotent"] is not True:
        raise ValueError("reset=never requires idempotent=true")
    coverage = _object(scope["coverage"], {"handles", "globals", "threads", "syscalls", "io"},
                       "scope.coverage")
    for key in ("handles", "threads", "syscalls", "io"):
        if type(coverage[key]) is not bool:
            raise ValueError("coverage." + key + " must be boolean")
    if not isinstance(coverage["globals"], list) or any(not isinstance(item, str) for item in coverage["globals"]):
        raise ValueError("coverage.globals must be a list of strings")
    if not coverage["handles"] and sequence["handles"]:
        raise ValueError("handles are declared but coverage.handles is false")

    entrypoint = _identifier(sequence["entrypoint"], "entrypoint")
    includes = sequence["includes"]
    if not isinstance(includes, list) or any(
            not isinstance(item, str) or not _HEADER.fullmatch(item) or ".." in item for item in includes):
        raise ValueError("includes must be a list of relative or system header names")

    handles = sequence["handles"]
    if not isinstance(handles, list) or len(handles) > MAX_HANDLES:
        raise ValueError("handles must be a list of at most %d entries" % MAX_HANDLES)
    handle_ids: set[str] = set()
    for handle in handles:
        handle = _object(handle, {"id", "declaration", "init", "reset", "destroy"}, "handle")
        ident = _identifier(handle["id"], "handle.id")
        if ident in handle_ids:
            raise ValueError("duplicate handle id: " + ident)
        handle_ids.add(ident)
        _declaration(handle["declaration"], "handle.declaration", ident)
        _expression(handle["init"], "handle.init")
        if handle["reset"] is not None:
            _expression(handle["reset"], "handle.reset")
        if handle["destroy"] is not None:
            _expression(handle["destroy"], "handle.destroy")

    steps = sequence["steps"]
    if not isinstance(steps, list) or not steps or len(steps) > MAX_STEPS:
        raise ValueError("steps must be a non-empty list of at most %d entries" % MAX_STEPS)
    # Deduplicate unique input artifact hashes for memory budgeting and avoid re-hashing duplicates.
    unique_input_hashes: dict[str, tuple[str, int]] = {}
    max_slot_caps: list[int] = [0] * 8
    used_unique_input_bytes = 0
    entrypoint_called = False
    timed_steps = 0
    entrypoint_call_re = re.compile(rf"\b{re.escape(entrypoint)}\s*\(")
    for index, step in enumerate(steps):
        step = _object(step, {"index", "call", "inputs", "outputs", "work"}, "step",
                       optional={"expected", "label", "timed"})
        if step["index"] != index:
            raise ValueError("steps must be ordered and indexed from zero")
        if "label" in step and (not isinstance(step["label"], str) or not step["label"]):
            raise ValueError("step.label must be a non-empty string")
        if "timed" in step and type(step["timed"]) is not bool:
            raise ValueError("step.timed must be boolean")
        if step.get("timed", True):
            timed_steps += 1
        call_expr = _expression(step["call"], "step.call")
        if entrypoint_call_re.search(call_expr):
            entrypoint_called = True
        inputs, outputs = step["inputs"], step["outputs"]
        if not isinstance(inputs, list) or not isinstance(outputs, list):
            raise ValueError("step inputs/outputs must be lists")
        if not outputs:
            raise ValueError("step %d declares no output buffer" % index)
        if len(outputs) > 8 or len(inputs) > 8:
            raise ValueError("each step supports at most 8 inputs and 8 outputs")
        names: set[str] = set(handle_ids)
        derived: set[str] = set()
        for item in inputs:
            item = _object(item, {"name", "path", "sha256", "size"}, "input")
            name = _identifier(item["name"], "input.name")
            if name in names or name in derived or f"{name}_LEN" in names:
                raise ValueError("duplicate or colliding buffer name in step: " + name)
            names.add(name)
            derived.add(f"{name}_LEN")
            artifact = _contained(root, item["path"], reject_hardlinks=require_expected)
            size = _count(item["size"], "input.size")
            if not isinstance(item["sha256"], str) or not _HEX64.fullmatch(item["sha256"]):
                raise ValueError("input sha256 must be 64 lowercase hex digits: " + item["path"])
            art_key = str(artifact)
            if art_key not in unique_input_hashes:
                if artifact.stat().st_size != size:
                    raise ValueError("input size does not match its artifact: " + item["path"])
                actual_sha = _sha256(artifact)
                if actual_sha != item["sha256"]:
                    raise ValueError("input digest does not match its artifact: " + item["path"])
                unique_input_hashes[art_key] = (actual_sha, size)
                used_unique_input_bytes += size
            else:
                cached_sha, cached_size = unique_input_hashes[art_key]
                if size != cached_size or item["sha256"] != cached_sha:
                    raise ValueError("conflicting size/digest for shared input artifact: " + item["path"])
        ret_sized = 0
        for slot, item in enumerate(outputs):
            item = _object(item, {"name", "capacity"}, "output",
                           optional={"size_mode", "size_expr", "allow_empty_output"})
            name = _identifier(item["name"], "output.name")
            if name in names or name in derived or f"{name}_CAP" in names:
                raise ValueError("input and output names collide in step: " + name)
            names.add(name)
            derived.add(f"{name}_CAP")
            cap = _count(item["capacity"], "output.capacity", minimum=0, maximum=MAX_CAPACITY)
            if cap + 64 > max_slot_caps[slot]:
                max_slot_caps[slot] = cap + 64
            mode = item.get("size_mode", "ret")
            if mode not in ("ret", "capacity", "expr"):
                raise ValueError("output.size_mode must be 'ret', 'capacity', or 'expr'")
            if mode == "expr":
                if "size_expr" not in item:
                    raise ValueError("output.size_mode='expr' requires output.size_expr")
                _expression(item["size_expr"], "output.size_expr")
            elif "size_expr" in item:
                raise ValueError("output.size_expr is only valid with size_mode='expr'")
            if "allow_empty_output" in item and type(item["allow_empty_output"]) is not bool:
                raise ValueError("output.allow_empty_output must be boolean")
            if mode == "ret":
                ret_sized += 1
        if len(outputs) > 1 and ret_sized > 1:
            raise ValueError("multi-output step %d may have at most one size_mode='ret' output" % index)
        if used_unique_input_bytes + sum(max_slot_caps) > MAX_BYTES:
            raise ValueError("sequence exceeds total unique input+output memory budget")
        _work(step["work"])
        expected = step.get("expected")
        if expected is None:
            if require_expected:
                raise ValueError("step %d has no expected oracle" % index)
            continue
        expected = _object(expected, {"ret", "outputs", "inputs"}, "step.expected")
        _count(expected["ret"], "expected.ret")
        if not isinstance(expected["outputs"], dict) or not isinstance(expected["inputs"], dict):
            raise ValueError("expected outputs/inputs must be objects")
        output_map = {item["name"]: item for item in outputs}
        input_map = {item["name"]: item for item in inputs}
        if set(expected["outputs"]) != set(output_map):
            raise ValueError("expected outputs must cover every declared output")
        if set(expected["inputs"]) != set(input_map):
            raise ValueError("expected inputs must cover every declared input")
        for name, digest in expected["outputs"].items():
            digest = _digest(digest, "expected.outputs." + name)
            out_spec = output_map[name]
            if digest["size"] > out_spec["capacity"]:
                raise ValueError("expected output exceeds its declared capacity: " + name)
            out_mode = out_spec.get("size_mode", "ret")
            if out_mode == "ret" and digest["size"] != expected["ret"]:
                raise ValueError(f"expected output size for {name} does not match size_mode=ret")
            if out_mode == "capacity" and digest["size"] != out_spec["capacity"]:
                raise ValueError(f"expected output size for {name} does not match size_mode=capacity")
        for name, digest in expected["inputs"].items():
            digest = _digest(digest, "expected.inputs." + name)
            if digest["size"] != input_map[name]["size"] or digest["sha256"] != input_map[name]["sha256"]:
                raise ValueError("expected input digest does not match declared input artifact: " + name)

    if not entrypoint_called:
        raise ValueError(f"no sequence step invokes the declared entrypoint {entrypoint!r}")
    if timed_steps == 0:
        raise ValueError("sequence must have at least one timed step")

    limitations = sequence["limitations"]
    if not isinstance(limitations, list) or any(not isinstance(item, str) for item in limitations):
        raise ValueError("limitations must be a list of strings")
    if "compilation" in sequence:
        compilation = _object(sequence["compilation"], {"provenance", "entrypoint"}, "compilation")
        _verify_file(compilation["provenance"], label="sequence compilation provenance")
        if compilation["entrypoint"] != sequence["entrypoint"]:
            raise ValueError("sequence compilation entrypoint mismatch")
        if require_expected:
            sealed_comp = verify_compilation(compilation["provenance"]["path"])
            if sealed_comp["entrypoint"] != sequence["entrypoint"]:
                raise ValueError("bound compilation provenance entrypoint mismatch")
    if "trace" in sequence:
        trace_ref = _object(sequence["trace"], {"path", "sha256", "size"}, "trace")
        trace_size = _count(trace_ref["size"], "trace.size", minimum=0, maximum=MAX_BYTES)
        if not isinstance(trace_ref["sha256"], str) or not _HEX64.fullmatch(trace_ref["sha256"]):
            raise ValueError("trace.sha256 must be 64 lowercase hex digits")
        trace_file = _contained(root, trace_ref["path"], reject_hardlinks=require_expected)
        if trace_file.stat().st_size != trace_size or _sha256(trace_file) != trace_ref["sha256"]:
            raise ValueError("recorded trace.jsonl changed since sealing")
        if requested_trace is not None and trace_file != requested_trace:
            raise ValueError("requested trace.jsonl does not match sealed sequence trace")
        if require_expected:
            _validate_trace_consistency(trace_file, sequence)
    elif requested_trace is not None:
        raise ValueError("sealed sequence does not reference a trace.jsonl artifact")
    return sequence, root


def _c_string(value: str) -> str:
    """Encode ``value`` as a valid C99/C++ string literal using octal escapes over UTF-8."""
    out = ['"']
    for b in value.encode("utf-8"):
        if b == 0x5C:
            out.append("\\\\")
        elif b == 0x22:
            out.append('\\"')
        elif b == 0x0A:
            out.append("\\n")
        elif b == 0x0D:
            out.append("\\r")
        elif b == 0x09:
            out.append("\\t")
        elif 0x20 <= b <= 0x7E:
            out.append(chr(b))
        else:
            out.append(f"\\{b:03o}")
    out.append('"')
    return "".join(out)


def _include_line(header: str) -> str:
    if header.startswith("<") and header.endswith(">"):
        return f"#include {header}"
    return f'#include "{header}"'


def _expected_bytes_breakdown(sequence: dict[str, Any]) -> tuple[int, int]:
    in_bytes, out_bytes = 0, 0
    for step in sequence["steps"]:
        expected = step.get("expected")
        if not expected:
            continue
        out_bytes += sum(item["size"] for item in expected["outputs"].values())
        in_bytes += sum(item["size"] for item in expected["inputs"].values())
    return in_bytes, out_bytes


def _emit_driver(sequence: dict[str, Any], *, passes: int) -> str:
    """Render a compact table-driven C/C++ record & replay driver.

    - Unique input files are loaded once into ``cpu_xray_in_bufs[]`` via
      ``openat(O_NOFOLLOW | O_NONBLOCK)``. SHA-256 verification runs in ``verify``
      mode and is skipped in ``iters`` mode (which reads from Python's private
      ``0700`` pre-verified staging dir) so startup SHA-256 never dilutes PMU ratios.
    - Output buffers are allocated once per slot at the max slot capacity and
      reused across steps (bounded memory + warm cache lines).
    - Identical ``(call, input_names, output_specs)`` templates share one ``switch``
      case, so 2000-step sequences compile in <0.5s with <1 KiB timed ``.text``.
    - Evidence lines write strictly to an inherited FD (>= 3) with per-run nonce
      and completion sentinel.
    """
    scope = sequence["scope"]
    handles = sequence["handles"]
    steps = sequence["steps"]
    reset = scope["reset"]
    has_reset_expression = bool(handles) and all(handle["reset"] is not None for handle in handles)

    # Deduplicate unique input artifacts across all steps.
    unique_inputs: list[tuple[str, int, str]] = []
    input_index_map: dict[tuple[str, int, str], int] = {}
    for step in steps:
        for item in step["inputs"]:
            key = (item["path"], item["size"], item["sha256"])
            if key not in input_index_map:
                input_index_map[key] = len(unique_inputs)
                unique_inputs.append(key)

    # Compute max capacity per output slot (0..7).
    max_outputs = max(len(step["outputs"]) for step in steps)
    slot_caps = [0] * max_outputs
    for step in steps:
        for slot, item in enumerate(step["outputs"]):
            if item["capacity"] > slot_caps[slot]:
                slot_caps[slot] = item["capacity"]

    # Deduplicate call templates: (call_expr, tuple(in_names), tuple((out_name, size_mode, size_expr))).
    templates: list[tuple[str, tuple[str, ...], tuple[tuple[str, str, str], ...]]] = []
    template_map: dict[tuple[str, tuple[str, ...], tuple[tuple[str, str, str], ...]], int] = {}
    step_kinds: list[int] = []
    for step in steps:
        tkey = (
            step["call"],
            tuple(item["name"] for item in step["inputs"]),
            tuple((item["name"], item.get("size_mode", "ret"), item.get("size_expr", ""))
                  for item in step["outputs"]),
        )
        if tkey not in template_map:
            template_map[tkey] = len(templates)
            templates.append(tkey)
        step_kinds.append(template_map[tkey])

    def reset_lines(indent: str) -> list[str]:
        if not handles:
            return []
        if has_reset_expression:
            return [indent + "cpu_xray_handles_reset();"]
        return [indent + "cpu_xray_handles_destroy();", indent + "cpu_xray_handles_init();"]

    lines: list[str] = [
        "/* Generated by cpu-xray sequence replay (table-driven). Do not edit. */",
        "#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)",
        "#define _POSIX_C_SOURCE 200809L",
        "#endif",
        "#include <errno.h>",
        "#include <fcntl.h>",
        "#include <limits.h>",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <sys/stat.h>",
        "#include <unistd.h>",
        *[_include_line(header) for header in sequence["includes"]],
        "",
        "#define CPU_XRAY_GUARD 32",
        f"#define CPU_XRAY_NUM_UNIQUE_IN {len(unique_inputs)}",
        f"#define CPU_XRAY_NUM_OUT_SLOTS {max_outputs}",
        f"#define CPU_XRAY_NUM_STEPS {len(steps)}",
        "static int cpu_xray_failed = 0;",
        "static volatile int64_t cpu_xray_sink = 0;",
        "static FILE *cpu_xray_ev = NULL;",
        'static const char *cpu_xray_nonce = "";',
        "",
        "static uint64_t cpu_xray_fnv(const uint8_t *p, size_t n) {",
        "    uint64_t h = 14695981039346656037ULL;",
        "    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }",
        "    return h;",
        "}",
        "",
        _C_SHA256,
        "",
        _C_LOADER,
        "",
        "static void cpu_xray_check_guards(const uint8_t *backing, size_t cap, int step, const char *name) {",
        "    for (size_t i = 0; i < CPU_XRAY_GUARD; i++) {",
        "        if (backing[i] != 0xDE || backing[CPU_XRAY_GUARD + cap + i] != 0xEF) {",
        '            fprintf(stderr, "SEQUENCE_CANARY_OOB step=%d out=%s\\n", step, name);',
        "            cpu_xray_failed = 1;",
        "            return;",
        "        }",
        "    }",
        "}",
        "",
    ]
    for handle in handles:
        lines.append("static " + handle["declaration"])
    lines.append("")
    lines.append("static void cpu_xray_handles_init(void) {")
    for handle in handles:
        lines.append("    " + handle["init"] + ";")
    lines.append("}")
    lines.append("")
    lines.append("static void cpu_xray_handles_destroy(void) {")
    for handle in reversed(handles):
        if handle["destroy"] is not None:
            lines.append("    " + handle["destroy"] + ";")
    lines.append("}")
    lines.append("")
    if has_reset_expression:
        lines.append("static void cpu_xray_handles_reset(void) {")
        for handle in handles:
            lines.append("    " + handle["reset"] + ";")
        lines.append("}")
        lines.append("")

    # Unique input specs table + runtime buffer pointers.
    lines.append("typedef struct { const char *path; size_t size; const char *sha256; } cpu_xray_in_spec_t;")
    if unique_inputs:
        lines.append("static const cpu_xray_in_spec_t cpu_xray_in_specs[CPU_XRAY_NUM_UNIQUE_IN] = {")
        for path, size, sha in unique_inputs:
            lines.append(f"    {{{_c_string(path)}, {size}u, {_c_string(sha)}}},")
        lines.append("};")
        lines.append("static uint8_t *cpu_xray_in_bufs[CPU_XRAY_NUM_UNIQUE_IN];")
    else:
        lines.append("static uint8_t *cpu_xray_in_bufs[1];")
    lines.append("static const size_t cpu_xray_slot_caps[CPU_XRAY_NUM_OUT_SLOTS] = {"
                 + ", ".join(f"{c}u" for c in slot_caps) + "};")
    lines.append("static uint8_t *cpu_xray_out_bufs[CPU_XRAY_NUM_OUT_SLOTS];")
    lines.append("")

    # Compact step descriptor table.
    lines.extend([
        "typedef struct {",
        "    int index;",
        "    int call_kind;",
        "    int timed;",
        "    int in_count;",
        "    int in_ids[8];",
        "    size_t in_sizes[8];",
        "    const char *in_names[8];",
        "    int out_count;",
        "    size_t out_caps[8];",
        "    const char *out_names[8];",
        "    int has_expected;",
        "    int64_t expected_ret;",
        "    size_t expected_out_sizes[8];",
        "    uint64_t expected_out_fnv[8];",
        "    const char *expected_out_sha[8];",
        "    int work_bpo;",
        "    int work_ops;",
        "    const char *call_json;",
        "} cpu_xray_step_t;",
        "static const cpu_xray_step_t cpu_xray_steps[CPU_XRAY_NUM_STEPS] = {",
    ])
    for idx, (step, kind) in enumerate(zip(steps, step_kinds)):
        ins = step["inputs"]
        outs = step["outputs"]
        in_ids = [input_index_map[(it["path"], it["size"], it["sha256"])] for it in ins]
        in_sizes = [it["size"] for it in ins]
        in_names = [it["name"] for it in ins]
        out_caps = [it["capacity"] for it in outs]
        out_names = [it["name"] for it in outs]
        exp = step.get("expected")
        has_exp = 1 if exp is not None else 0
        exp_ret = exp["ret"] if exp is not None else 0
        exp_osizes = [exp["outputs"][it["name"]]["size"] if exp is not None else 0 for it in outs]
        exp_ofnv = [exp["outputs"][it["name"]]["fnv1a64"] if exp is not None else "0" for it in outs]
        exp_osha = [exp["outputs"][it["name"]]["sha256"] if exp is not None else "" for it in outs]
        pad_i = lambda lst, fill: lst + [fill] * (8 - len(lst))
        lines.append(
            "    {"
            f"{idx}, {kind}, {1 if step.get('timed', True) else 0}, {len(ins)}, "
            "{" + ", ".join(str(x) for x in pad_i(in_ids, 0)) + "}, "
            "{" + ", ".join(f"{x}u" for x in pad_i(in_sizes, 0)) + "}, "
            "{" + ", ".join(_c_string(x) for x in pad_i(in_names, "")) + "}, "
            f"{len(outs)}, "
            "{" + ", ".join(f"{x}u" for x in pad_i(out_caps, 0)) + "}, "
            "{" + ", ".join(_c_string(x) for x in pad_i(out_names, "")) + "}, "
            f"{has_exp}, {exp_ret}LL, "
            "{" + ", ".join(f"{x}u" for x in pad_i(exp_osizes, 0)) + "}, "
            "{" + ", ".join(f"0x{x}ULL" for x in pad_i(exp_ofnv, "0")) + "}, "
            "{" + ", ".join(_c_string(x) for x in pad_i(exp_osha, "")) + "}, "
            f"{step['work']['bytes_per_operation']}, {step['work']['operations']}, "
            f"{_c_string(json.dumps(step['call']))}"
            "},"
        )
    lines.append("};")
    lines.append("")

    # Prepare & release buffers once.
    lines.append("static void cpu_xray_prepare(const char *root, int verify_sha) {")
    if unique_inputs:
        lines.append("    for (int i = 0; i < CPU_XRAY_NUM_UNIQUE_IN; i++) {")
        lines.append("        cpu_xray_in_bufs[i] = cpu_xray_load(root, cpu_xray_in_specs[i].path, "
                     "cpu_xray_in_specs[i].size, cpu_xray_in_specs[i].sha256, verify_sha);")
        lines.append("    }")
    else:
        lines.append("    (void)root; (void)verify_sha;")
    lines.append("    for (int k = 0; k < CPU_XRAY_NUM_OUT_SLOTS; k++) {")
    lines.append("        size_t total = CPU_XRAY_GUARD + cpu_xray_slot_caps[k] + CPU_XRAY_GUARD;")
    lines.append("        cpu_xray_out_bufs[k] = (uint8_t *)calloc(total, 1);")
    lines.append('        if (!cpu_xray_out_bufs[k]) { fprintf(stderr, "SEQUENCE_ALLOC_FAILED\\n"); exit(4); }')
    lines.append("    }")
    lines.append("}")
    lines.append("")
    lines.append("static void cpu_xray_release(void) {")
    if unique_inputs:
        lines.append("    for (int i = 0; i < CPU_XRAY_NUM_UNIQUE_IN; i++) free(cpu_xray_in_bufs[i]);")
    lines.append("    for (int k = 0; k < CPU_XRAY_NUM_OUT_SLOTS; k++) free(cpu_xray_out_bufs[k]);")
    lines.append("}")
    lines.append("")

    # Dispatch helper: executes one step's call and populates out_sizes[].
    lines.append("static int64_t cpu_xray_exec_step(const cpu_xray_step_t *st, size_t out_sizes[8], int check_bounds) {")
    lines.append("    int64_t RET = -1;")
    lines.append("    switch (st->call_kind) {")
    for kind_id, (call_expr, in_names, out_specs) in enumerate(templates):
        lines.append(f"        case {kind_id}: {{")
        for pos, name in enumerate(in_names):
            lines.append(f"            uint8_t *{name} = cpu_xray_in_bufs[st->in_ids[{pos}]];")
            lines.append(f"            const size_t {name}_LEN = st->in_sizes[{pos}];")
            lines.append(f"            (void){name}_LEN;")
        for pos, (name, _, _) in enumerate(out_specs):
            lines.append(f"            uint8_t *{name} = cpu_xray_out_bufs[{pos}] + CPU_XRAY_GUARD;")
            lines.append(f"            const size_t {name}_CAP = st->out_caps[{pos}];")
            lines.append(f"            (void){name}_CAP;")
        for name in list(in_names) + [o[0] for o in out_specs]:
            lines.append(f'            __asm__ __volatile__("" : : "r"({name}) : "memory");')
        lines.append(f"            RET = (int64_t)({call_expr});")
        lines.append("            cpu_xray_sink ^= RET;")
        for name in list(in_names) + [o[0] for o in out_specs]:
            lines.append(f'            __asm__ __volatile__("" : : "r"({name}) : "memory");')
        lines.append("            if (check_bounds) {")
        lines.append("                if (RET < 0) {")
        lines.append('                    fprintf(stderr, "SEQUENCE_BAD_RET step=%d ret=%lld\\n", st->index, (long long)RET);')
        lines.append("                    cpu_xray_failed = 1; return -1;")
        lines.append("                }")
        for pos, (name, size_mode, size_expr) in enumerate(out_specs):
            if size_mode == "ret":
                lines.append(f"                if ((uint64_t)RET > {name}_CAP) {{")
                lines.append(f'                    fprintf(stderr, "SEQUENCE_BAD_RET step=%d ret=%lld cap=%zu\\n", st->index, (long long)RET, {name}_CAP);')
                lines.append("                    cpu_xray_failed = 1; return -1;")
                lines.append("                }")
                lines.append(f"                out_sizes[{pos}] = (size_t)RET;")
            elif size_mode == "capacity":
                lines.append(f"                out_sizes[{pos}] = {name}_CAP;")
            else:
                lines.append(f"                int64_t cpu_xray_osz = (int64_t)({size_expr});")
                lines.append(f"                if (cpu_xray_osz < 0 || (uint64_t)cpu_xray_osz > {name}_CAP) {{")
                lines.append(f'                    fprintf(stderr, "SEQUENCE_BAD_RET step=%d out={name} size=%lld cap=%zu\\n", st->index, (long long)cpu_xray_osz, {name}_CAP);')
                lines.append("                    cpu_xray_failed = 1; return -1;")
                lines.append("                }")
                lines.append(f"                out_sizes[{pos}] = (size_t)cpu_xray_osz;")
        lines.append("            }")
        lines.append("            break;")
        lines.append("        }")
    lines.append("        default: cpu_xray_failed = 1; return -1;")
    lines.append("    }")
    lines.append("    return RET;")
    lines.append("}")
    lines.append("")

    # Verify loop.
    lines.append("static void cpu_xray_run_steps(int pass_index) {")
    lines.append("    for (int si = 0; si < CPU_XRAY_NUM_STEPS; si++) {")
    lines.append("        const cpu_xray_step_t *st = &cpu_xray_steps[si];")
    if reset == "before_step":
        lines.append("        if (si > 0 || pass_index > 0) {")
        lines.extend(reset_lines("            "))
        lines.append("        }")
    lines.append("        for (int k = 0; k < st->out_count; k++) {")
    lines.append("            size_t cap = st->out_caps[k];")
    lines.append("            if (cap) memset(cpu_xray_out_bufs[k] + CPU_XRAY_GUARD, 0xA5, cap);")
    lines.append("            memset(cpu_xray_out_bufs[k], 0xDE, CPU_XRAY_GUARD);")
    lines.append("            memset(cpu_xray_out_bufs[k] + CPU_XRAY_GUARD + cap, 0xEF, CPU_XRAY_GUARD);")
    lines.append("        }")
    lines.append("        size_t out_sizes[8] = {0};")
    lines.append("        int64_t RET = cpu_xray_exec_step(st, out_sizes, 1);")
    lines.append("        if (RET < 0) return;")
    lines.append("        uint64_t out_fnv[8] = {0};")
    lines.append("        char out_sha[8][65];")
    lines.append("        for (int k = 0; k < st->out_count; k++) {")
    lines.append("            cpu_xray_check_guards(cpu_xray_out_bufs[k], st->out_caps[k], st->index, st->out_names[k]);")
    lines.append("            const uint8_t *ptr = cpu_xray_out_bufs[k] + CPU_XRAY_GUARD;")
    lines.append("            out_fnv[k] = cpu_xray_fnv(ptr, out_sizes[k]);")
    lines.append("            cpu_xray_sha256_hex(ptr, out_sizes[k], out_sha[k]);")
    lines.append("        }")
    lines.append("#ifdef CPU_XRAY_RECORD")
    lines.append("        if (pass_index == 0) {")
    lines.append('            fprintf(cpu_xray_ev, "RECORD:{\\"nonce\\":\\"%s\\",\\"step\\":%d,\\"fn\\":%s,\\"args\\":%s,\\"ret\\":%lld,\\"work\\":{\\"bytes_per_operation\\":%d,\\"operations\\":%d},\\"in_sha\\":{", '
                 f'cpu_xray_nonce, st->index, {_c_string(json.dumps(sequence["entrypoint"]))}, st->call_json, (long long)RET, st->work_bpo, st->work_ops);')
    lines.append("            for (int k = 0; k < st->in_count; k++) {")
    lines.append("                char isha[65];")
    lines.append("                cpu_xray_sha256_hex(cpu_xray_in_bufs[st->in_ids[k]], st->in_sizes[k], isha);")
    lines.append('                fprintf(cpu_xray_ev, "%s\\"%s\\":\\"%s\\"", k ? "," : "", st->in_names[k], isha);')
    lines.append("            }")
    lines.append('            fprintf(cpu_xray_ev, "},\\"out_sha\\":{");')
    lines.append("            for (int k = 0; k < st->out_count; k++) {")
    lines.append('                fprintf(cpu_xray_ev, "%s\\"%s\\":\\"%s\\"", k ? "," : "", st->out_names[k], out_sha[k]);')
    lines.append("            }")
    lines.append('            fprintf(cpu_xray_ev, "},\\"out_fnv1a64\\":{");')
    lines.append("            for (int k = 0; k < st->out_count; k++) {")
    lines.append('                fprintf(cpu_xray_ev, "%s\\"%s\\":\\"%016llx\\"", k ? "," : "", st->out_names[k], (unsigned long long)out_fnv[k]);')
    lines.append("            }")
    lines.append('            fprintf(cpu_xray_ev, "},\\"out_size\\":{");')
    lines.append("            for (int k = 0; k < st->out_count; k++) {")
    lines.append('                fprintf(cpu_xray_ev, "%s\\"%s\\":%zu", k ? "," : "", st->out_names[k], out_sizes[k]);')
    lines.append("            }")
    lines.append('            fprintf(cpu_xray_ev, "}}\\n");')
    lines.append("        }")
    lines.append("#endif")
    lines.append('        fprintf(cpu_xray_ev, "SEQ:{\\"nonce\\":\\"%s\\",\\"kind\\":\\"step\\",\\"pass\\":%d,\\"step\\":%d,\\"ret\\":%lld,\\"outputs\\":{", '
                 'cpu_xray_nonce, pass_index, st->index, (long long)RET);')
    lines.append("        for (int k = 0; k < st->out_count; k++) {")
    lines.append('            fprintf(cpu_xray_ev, "%s\\"%s\\":{\\"size\\":%zu,\\"fnv1a64\\":\\"%016llx\\",\\"sha256\\":\\"%s\\"}", '
                 'k ? "," : "", st->out_names[k], out_sizes[k], (unsigned long long)out_fnv[k], out_sha[k]);')
    lines.append("        }")
    lines.append('        fprintf(cpu_xray_ev, "}}\\n");')
    lines.append("#ifndef CPU_XRAY_RECORD")
    lines.append("        if (st->has_expected) {")
    lines.append('            if (RET != st->expected_ret) { fprintf(stderr, "SEQUENCE_RET_MISMATCH step=%d expected=%lld got=%lld\\n", st->index, (long long)st->expected_ret, (long long)RET); cpu_xray_failed = 1; }')
    lines.append("            for (int k = 0; k < st->out_count; k++) {")
    lines.append("                if (out_sizes[k] != st->expected_out_sizes[k] || out_fnv[k] != st->expected_out_fnv[k] || strcmp(out_sha[k], st->expected_out_sha[k]) != 0) {")
    lines.append('                    fprintf(stderr, "SEQUENCE_OUTPUT_MISMATCH step=%d out=%s expected_size=%zu\\n", st->index, st->out_names[k], st->expected_out_sizes[k]);')
    lines.append("                    cpu_xray_failed = 1;")
    lines.append("                }")
    lines.append("            }")
    lines.append("        }")
    lines.append("#endif")
    lines.append("    }")
    lines.append("}")
    lines.append("")

    # Compact timed loop (executes ONLY timed steps; tiny L1I footprint).
    lines.append("static void cpu_xray_run_timed(long long reps) {")
    lines.append("    size_t unused_sizes[8];")
    lines.append("    for (long long r = 0; r < reps; r++) {")
    if reset == "before_sample":
        lines.append("        if (r > 0) {")
        lines.extend(reset_lines("            "))
        lines.append("        }")
    lines.append("        int timed_idx = 0;")
    lines.append("        for (int si = 0; si < CPU_XRAY_NUM_STEPS; si++) {")
    lines.append("            const cpu_xray_step_t *st = &cpu_xray_steps[si];")
    lines.append("            if (!st->timed) continue;")
    if reset == "before_step":
        lines.append("            if (timed_idx > 0 || r > 0) {")
        lines.extend(reset_lines("                "))
        lines.append("            }")
    lines.append("            (void)cpu_xray_exec_step(st, unused_sizes, 0);")
    lines.append("            timed_idx++;")
    lines.append("        }")
    lines.append("    }")
    lines.append("}")
    lines.append("")

    # main(): strict argument/FD parsing; SHA-256 verification only in verify mode.
    lines.append("int main(int argc, char **argv) {")
    lines.append('    const char *mode = (argc >= 2) ? argv[1] : "verify";')
    lines.append('    const char *root = (argc >= 3) ? argv[2] : ".";')
    lines.append("    long long reps = 1;")
    lines.append("    if (argc >= 4) {")
    lines.append("        char *end = NULL; errno = 0;")
    lines.append("        reps = strtoll(argv[3], &end, 10);")
    lines.append('        if (errno != 0 || !end || *end != \'\\0\' || reps < 1 || reps > INT32_MAX) { fprintf(stderr, "invalid reps\\n"); return 2; }')
    lines.append("    }")
    lines.append('    if (strcmp(mode, "verify") == 0) {')
    lines.append('        if (argc < 6 || !argv[5][0]) { fprintf(stderr, "missing evidence fd/nonce\\n"); return 2; }')
    lines.append("        char *fd_end = NULL; errno = 0;")
    lines.append("        long ev_fd = strtol(argv[4], &fd_end, 10);")
    lines.append('        if (errno != 0 || !fd_end || *fd_end != \'\\0\' || ev_fd < 3 || ev_fd > INT_MAX) { fprintf(stderr, "invalid evidence fd\\n"); return 2; }')
    lines.append("        cpu_xray_nonce = argv[5];")
    lines.append('        cpu_xray_ev = fdopen((int)ev_fd, "w");')
    lines.append('        if (!cpu_xray_ev) { fprintf(stderr, "evidence fd open failed\\n"); return 2; }')
    lines.append("        cpu_xray_prepare(root, 1);")
    lines.append("        cpu_xray_handles_init();")
    lines.append(f"        for (int pass = 0; pass < {passes}; pass++) {{")
    if reset == "before_sample":
        lines.append("            if (pass > 0) {")
        lines.extend(reset_lines("                "))
        lines.append("            }")
    lines.append("            cpu_xray_run_steps(pass);")
    lines.append("            for (int si = 0; si < CPU_XRAY_NUM_STEPS; si++) {")
    lines.append("                const cpu_xray_step_t *st = &cpu_xray_steps[si];")
    lines.append("                for (int k = 0; k < st->in_count; k++) {")
    lines.append("                    char isha[65];")
    lines.append("                    const uint8_t *buf = cpu_xray_in_bufs[st->in_ids[k]];")
    lines.append("                    cpu_xray_sha256_hex(buf, st->in_sizes[k], isha);")
    lines.append('                    fprintf(cpu_xray_ev, "SEQ:{\\"nonce\\":\\"%s\\",\\"kind\\":\\"inputs\\",\\"pass\\":%d,\\"step\\":%d,\\"name\\":\\"%s\\",\\"size\\":%zu,\\"fnv1a64\\":\\"%016llx\\",\\"sha256\\":\\"%s\\"}\\n", '
                 'cpu_xray_nonce, pass, st->index, st->in_names[k], st->in_sizes[k], (unsigned long long)cpu_xray_fnv(buf, st->in_sizes[k]), isha);')
    lines.append("                }")
    lines.append("            }")
    lines.append("        }")
    lines.append("        cpu_xray_handles_destroy();")
    lines.append('        if (!cpu_xray_failed) fprintf(cpu_xray_ev, "SEQ:{\\"nonce\\":\\"%s\\",\\"kind\\":\\"done\\"}\\n", cpu_xray_nonce);')
    lines.append("        fflush(cpu_xray_ev);")
    lines.append("        fclose(cpu_xray_ev);")
    lines.append("        cpu_xray_release();")
    lines.append("        return cpu_xray_failed ? 1 : 0;")
    lines.append('    } else if (strcmp(mode, "iters") == 0) {')
    lines.append("        cpu_xray_prepare(root, 0);")
    lines.append("        cpu_xray_handles_init();")
    lines.append("        cpu_xray_run_timed(reps);")
    lines.append("        cpu_xray_handles_destroy();")
    lines.append("        cpu_xray_release();")
    lines.append("        return 0;")
    lines.append("    } else {")
    lines.append('        fprintf(stderr, "unknown mode: %s\\n", mode);')
    lines.append("        return 2;")
    lines.append("    }")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def _parse_records(text: str, expected_nonce: str, *,
                   expect_recorded: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    steps, inputs, recorded = [], [], []
    done_seen = 0
    for line in text.splitlines():
        if line.startswith("RECORD:"):
            if not expect_recorded:
                raise ValueError("unexpected RECORD line during non-recording run")
            if done_seen:
                raise ValueError("RECORD line emitted after completion sentinel")
            try:
                row = _read_json_text(line[7:])
            except ValueError as error:
                raise ValueError("malformed RECORD line: " + str(error)) from error
            if not isinstance(row, dict) or row.get("nonce") != expected_nonce:
                raise ValueError("RECORD line missing or mismatched run nonce")
            recorded.append({k: v for k, v in row.items() if k != "nonce"})
            continue
        if not line.startswith("SEQ:"):
            raise ValueError("unexpected non-protocol line on evidence channel")
        try:
            record = _read_json_text(line[4:])
        except ValueError as error:
            raise ValueError("malformed sequence record: " + str(error)) from error
        if not isinstance(record, dict) or record.get("nonce") != expected_nonce:
            raise ValueError("sequence record missing or mismatched run nonce")
        kind = record.get("kind")
        if kind == "done":
            done_seen += 1
            continue
        if kind not in ("step", "inputs"):
            raise ValueError("unexpected sequence record kind")
        if done_seen:
            raise ValueError("evidence emitted after completion sentinel")
        clean = {k: v for k, v in record.items() if k != "nonce"}
        (steps if kind == "step" else inputs).append(clean)
    if done_seen != 1:
        raise ValueError("sequence verification did not reach its completion sentinel")
    return steps, inputs, recorded


def _run(binary: Path, mode: str, root: Path, reps: int, timeout: float, *,
         environment: dict[str, str] | None = None,
         expect_recorded: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str | None, str]:
    nonce = secrets.token_hex(16)
    env = _sanitized_env(environment)
    with tempfile.TemporaryFile(mode="w+b") as ev_file:
        ev_fd = ev_file.fileno()
        cmd = [str(binary), mode, str(root), str(reps), str(ev_fd), nonce]
        try:
            with subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, start_new_session=True, env=env, pass_fds=(ev_fd,),
            ) as proc:
                try:
                    _, stderr = proc.communicate(timeout=timeout)
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                returncode = proc.returncode
        except subprocess.TimeoutExpired:
            return [], [], [], "SEQUENCE_TIMEOUT", f"sequence {mode} exceeded {timeout:g}s"
        except (OSError, UnicodeError) as error:
            return [], [], [], "SEQUENCE_EXEC_FAILED", str(error)
        ev_file.seek(0)
        try:
            ev_text = ev_file.read().decode("utf-8")
        except UnicodeDecodeError as error:
            return [], [], [], "SEQUENCE_EXEC_FAILED", "non-UTF-8 evidence stream: " + str(error)
    if returncode:
        detail = stderr.strip()[-800:] or f"exit={returncode}"
        category = ("SEQUENCE_CANARY_OOB" if "SEQUENCE_CANARY_OOB" in stderr else
                    "SEQUENCE_BAD_RET" if "SEQUENCE_BAD_RET" in stderr else
                    "SEQUENCE_OUTPUT_MISMATCH" if "SEQUENCE_OUTPUT_MISMATCH" in stderr else
                    "SEQUENCE_RET_MISMATCH" if "SEQUENCE_RET_MISMATCH" in stderr else
                    "SEQUENCE_INPUT_FAILED" if "SEQUENCE_INPUT" in stderr else
                    "SEQUENCE_EXEC_FAILED")
        return [], [], [], category, detail
    try:
        steps, inputs, recorded = _parse_records(ev_text, nonce, expect_recorded=expect_recorded)
    except ValueError as error:
        return [], [], [], "SEQUENCE_EXEC_FAILED", str(error)
    return steps, inputs, recorded, None, ""


def _index_inputs(inputs: list[dict[str, Any]]) -> dict[tuple[int, int, str], dict[str, Any]]:
    indexed: dict[tuple[int, int, str], dict[str, Any]] = {}
    for item in inputs:
        p_idx, s_idx, name = item.get("pass"), item.get("step"), item.get("name")
        if type(p_idx) is not int or type(s_idx) is not int or not isinstance(name, str):
            raise ValueError("malformed input evidence row")
        key = (p_idx, s_idx, name)
        if key in indexed:
            raise ValueError(f"duplicate input evidence row for {key}")
        indexed[key] = item
    return indexed


def _verify_pass_coverage(sequence: dict[str, Any], steps: list[dict[str, Any]],
                          inputs: list[dict[str, Any]], expected_passes: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    declared = sequence["steps"]
    expected_step_count = len(declared) * expected_passes
    if len(steps) != expected_step_count:
        raise ValueError(f"sequence emitted {len(steps)} step rows; expected {expected_step_count} across {expected_passes} pass(es)")
    expected_input_count = sum(len(s["inputs"]) for s in declared) * expected_passes
    if len(inputs) != expected_input_count:
        raise ValueError(f"sequence emitted {len(inputs)} input rows; expected {expected_input_count}")
    input_map = _index_inputs(inputs)

    rows: list[dict[str, Any]] = []
    in_bytes_total = 0
    out_bytes_total = 0
    for pass_index in range(expected_passes):
        pass_steps = steps[pass_index * len(declared):(pass_index + 1) * len(declared)]
        seen_steps: set[int] = set()
        for step, record in zip(declared, pass_steps):
            if record.get("pass") != pass_index or record.get("step") != step["index"]:
                raise ValueError("sequence records are out of order")
            seen_steps.add(step["index"])
            expected = step.get("expected")
            if expected is None:
                continue
            if record.get("ret") != expected["ret"]:
                rows.append({"pass": pass_index, "step": step["index"], "field": "ret",
                             "expected": expected["ret"], "actual": record.get("ret")})
            for name, digest in expected["outputs"].items():
                actual = (record.get("outputs") or {}).get(name)
                if (not isinstance(actual, dict) or actual.get("size") != digest["size"]
                        or actual.get("fnv1a64") != digest["fnv1a64"]
                        or actual.get("sha256") != digest["sha256"]):
                    rows.append({"pass": pass_index, "step": step["index"], "field": "output:" + name,
                                 "expected": digest, "actual": actual})
                else:
                    out_bytes_total += digest["size"]
            for name, digest in expected["inputs"].items():
                actual = input_map.get((pass_index, step["index"], name))
                if (actual is None or actual.get("size") != digest["size"]
                        or actual.get("fnv1a64") != digest["fnv1a64"]
                        or actual.get("sha256") != digest["sha256"]):
                    rows.append({"pass": pass_index, "step": step["index"], "field": "input:" + name,
                                 "expected": digest, "actual": actual})
                else:
                    in_bytes_total += digest["size"]
        if len(seen_steps) != len(declared):
            raise ValueError("incomplete step oracle coverage in pass %d" % pass_index)
    exp_in_pass, exp_out_pass = _expected_bytes_breakdown(sequence)
    if not rows and (in_bytes_total != exp_in_pass * expected_passes or out_bytes_total != exp_out_pass * expected_passes):
        raise ValueError("oracle byte coverage mismatch")
    coverage = {
        "passes_verified": expected_passes,
        "steps_per_pass": len(declared),
        "timed_steps_per_pass": sum(1 for s in declared if s.get("timed", True)),
        "input_bytes_checked_per_pass": exp_in_pass,
        "output_bytes_checked_per_pass": exp_out_pass,
        "bytes_checked_per_pass": exp_in_pass + exp_out_pass,
        "total_bytes_checked": in_bytes_total + out_bytes_total,
    }
    return rows, coverage


def _compile(sequence: dict[str, Any], sources: list[str | Path], include_dirs: list[str | Path],
             out_bin: Path, *, passes: int, record: bool = False, extra_cflags: list[str] | None,
             sealed_manifest: dict[str, Any] | None = None,
             sealed_replacements: dict[str, Path] | None = None,
             timeout: float = 60.0) -> tuple[bool, str]:
    from .c_harness import _compile_driver

    driver = _emit_driver(sequence, passes=passes)
    driver_defines = ["-DCPU_XRAY_RECORD"] if record else None
    return _compile_driver(
        driver, out_bin.name, sources, include_dirs, out_bin,
        extra_cflags=extra_cflags, sealed_manifest=sealed_manifest,
        sealed_replacements=sealed_replacements, driver_defines=driver_defines,
        timeout=timeout,
    )


def _stage_verified_inputs(sequence: dict[str, Any], root: Path, staged_root: Path) -> dict[str, tuple[Path, str, int]]:
    """Copy and verify every unique bundle input once into a private ``0700`` dir for timed ``iters``."""
    staged_root.mkdir(mode=0o700, parents=True, exist_ok=False)
    staged_records: dict[str, tuple[Path, str, int]] = {}
    for step in sequence["steps"]:
        for item in step["inputs"]:
            rel = item["path"]
            if rel in staged_records:
                continue
            src = _contained(root, rel, reject_hardlinks=True)
            dst = staged_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o400)
            actual_sha = _sha256(dst)
            actual_size = dst.stat().st_size
            if actual_sha != item["sha256"] or actual_size != item["size"]:
                raise ValueError("input changed while staging for timed replay: " + rel)
            staged_records[rel] = (dst, actual_sha, actual_size)
    return staged_records


def _reverify_staged_inputs(staged_records: dict[str, tuple[Path, str, int]]) -> None:
    for rel, (dst, expected_sha, expected_size) in staged_records.items():
        if not dst.is_file() or dst.is_symlink() or dst.stat().st_size != expected_size or _sha256(dst) != expected_sha:
            raise ValueError("staged input modified during timed ABBA execution: " + rel)


def _calibrate_reps(binary: Path, staged_root: Path, timeout: float, env: dict[str, str]) -> int:
    """Measure one untimed rep to pick reps targeting ~200 ms of actual kernel work."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [str(binary), "iters", str(staged_root), "1"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=min(timeout, 15.0), env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return 1
    dt_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0 or dt_ms <= 0:
        return 1
    # Target ~200 ms per ABBA child so fixed process/fread startup stays < ~2%.
    return max(1, min(100000, int(round(200.0 / max(dt_ms, 0.05)))))


def _seal_bundle(destination: Path, sequence: dict[str, Any], root: Path,
                 steps: list[dict[str, Any]], inputs: list[dict[str, Any]],
                 recorded: list[dict[str, Any]], passes: int) -> tuple[dict[str, Any], Path]:
    declared = sequence["steps"]
    n_steps = len(declared)
    if len(steps) != n_steps * passes or len(recorded) != n_steps:
        raise ValueError("recording did not emit every step and trace row")
    # If reset != "never" (passes == 2), require pass 1 to reproduce pass 0 verbatim.
    pass0_steps = steps[:n_steps]
    for p in range(1, passes):
        other = steps[p * n_steps:(p + 1) * n_steps]
        for s0, sp in zip(pass0_steps, other):
            if s0.get("ret") != sp.get("ret") or s0.get("outputs") != sp.get("outputs"):
                raise ValueError(
                    f"sequence reset policy {sequence['scope']['reset']!r} is not reproducible: "
                    f"pass {p} step {s0.get('step')} diverged from pass 0"
                )
    input_map = _index_inputs(inputs)

    destination.mkdir(parents=True, exist_ok=False)
    try:
        input_dir = destination / "inputs"
        input_dir.mkdir()
        # Content-address deduplicate unique input artifacts by SHA-256.
        dedup_paths: dict[str, tuple[str, int]] = {}
        sealed_steps = []
        for step, record in zip(declared, pass0_steps):
            ret_val = _count(record.get("ret"), f"recorded ret for step {step['index']}", minimum=0, maximum=2**31 - 1)
            outputs = record.get("outputs")
            if not isinstance(outputs, dict) or set(outputs) != {item["name"] for item in step["outputs"]}:
                raise ValueError("recording did not emit every output for step %d" % step["index"])
            for out_spec in step["outputs"]:
                name = out_spec["name"]
                dig = _digest(outputs[name], "recorded output " + name)
                if (step["work"]["bytes_per_operation"] > 0 and out_spec["capacity"] > 0
                        and out_spec.get("size_mode", "ret") == "ret"
                        and not out_spec.get("allow_empty_output", False)
                        and dig["size"] == 0):
                    raise ValueError(
                        f"step {step['index']} output {name!r} recorded 0 bytes on a non-empty input under "
                        f"size_mode='ret' (common for return-0-means-OK APIs); set size_mode='expr' with "
                        f"size_expr, size_mode='capacity', or allow_empty_output=true"
                    )
            expected_inputs = {}
            new_inputs = []
            for item in step["inputs"]:
                source = _contained(root, item["path"])
                sha = item["sha256"]
                if sha not in dedup_paths:
                    rel_name = f"inputs/{sha[:16]}.bin"
                    target = destination / rel_name
                    shutil.copyfile(source, target)
                    artifact = _fingerprint(target, reject_hardlinks=True)
                    if artifact["sha256"] != sha or artifact["size"] != item["size"]:
                        raise ValueError("sequence input changed while sealing: " + item["path"])
                    dedup_paths[sha] = (rel_name, artifact["size"])
                rel_name, art_size = dedup_paths[sha]
                match = input_map.get((0, step["index"], item["name"]))
                if match is None:
                    raise ValueError("recording did not emit input evidence for step %d" % step["index"])
                _digest({"size": match["size"], "fnv1a64": match["fnv1a64"], "sha256": match["sha256"]},
                        "recorded input " + item["name"])
                if match["sha256"] != sha or match["size"] != art_size:
                    raise ValueError(f"recording input mutated during baseline step {step['index']}: {item['name']}")
                expected_inputs[item["name"]] = {"size": match["size"], "fnv1a64": match["fnv1a64"],
                                                 "sha256": match["sha256"]}
                new_inputs.append({"name": item["name"], "path": rel_name,
                                   "sha256": sha, "size": art_size})
            entry: dict[str, Any] = {
                "index": step["index"], "call": step["call"], "inputs": new_inputs,
                "outputs": step["outputs"],
                "expected": {"ret": ret_val, "outputs": outputs, "inputs": expected_inputs},
                "work": step["work"],
            }
            if "label" in step:
                entry["label"] = step["label"]
            if "timed" in step:
                entry["timed"] = step["timed"]
            sealed_steps.append(entry)
        trace_path = destination / "trace.jsonl"
        trace_text = "\n".join(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
                               for row in recorded) + "\n"
        trace_path.write_text(trace_text, encoding="utf-8")
        trace_fp = _fingerprint(trace_path, reject_hardlinks=True)
        sealed = {key: value for key, value in sequence.items() if key != "seal"}
        sealed["steps"] = sealed_steps
        sealed["complete"] = True
        sealed["trace"] = {"path": "trace.jsonl", "sha256": trace_fp["sha256"], "size": trace_fp["size"]}
        _validate_trace_consistency(trace_path, sealed)
        return _write_sealed(destination / "sequence.json", sealed), trace_path
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise


def _resolve_provenance(
    sequence: dict[str, Any], sources: list[str | Path],
    candidate_sources: list[str | Path] | None,
    provenance: str | Path | None, extra_cflags: list[str] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Path] | None]:
    reference = sequence.get("compilation")
    manifest: dict[str, Any] | None = None
    prov_fp: dict[str, Any] | None = None
    if provenance is not None:
        prov_fp = _fingerprint(provenance)
        manifest = verify_compilation(prov_fp["path"])
        if reference is not None:
            ref_path = Path(reference["provenance"]["path"]).resolve()
            if ref_path != Path(prov_fp["path"]).resolve() or reference["provenance"]["sha256"] != prov_fp["sha256"]:
                raise ValueError("provided provenance does not match the sequence's sealed compilation")
    elif reference is not None:
        prov_fp = dict(reference["provenance"])
        manifest = verify_compilation(Path(prov_fp["path"]))
    cand_replacements: dict[str, Path] | None = None
    if manifest is not None:
        if manifest.get("mode") != "objects":
            raise ValueError("driver-linked sequence requires an objects-mode sealed compilation (mode='objects')")
        if extra_cflags:
            raise ValueError("extra_cflags cannot be combined with a sealed compilation provenance")
        verify_source_matches_sealed(manifest, sources, require_identical=True, require_complete=True)
        if candidate_sources:
            cand_replacements = verify_source_matches_sealed(
                manifest, candidate_sources, require_identical=False, require_complete=False)
        if manifest["entrypoint"] != sequence["entrypoint"]:
            raise ValueError("sequence entrypoint does not match the sealed compilation")
    elif extra_cflags:
        validate_flags(extra_cflags, "extra_cflags", kind="compile")
    return manifest, prov_fp, cand_replacements


def record_sequence(spec_path: str | Path, sources: list[str | Path], *,
                    include_dirs: list[str | Path] | None = None,
                    output: str | Path, extra_cflags: list[str] | None = None,
                    provenance: str | Path | None = None,
                    reset_override: str | None = None,
                    timeout: float = 60.0) -> SequenceResult:
    """Compile with ``-DCPU_XRAY_RECORD``, run the spec on baseline (2 passes if stateful reset), and seal."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    sequence, root = validate_sequence(spec_path, require_expected=False)
    if reset_override is not None:
        if reset_override not in ("before_sample", "before_step", "never"):
            raise ValueError("unsupported reset policy: " + reset_override)
        if reset_override == "never" and not sequence["scope"]["idempotent"]:
            raise ValueError("reset=never requires scope.idempotent=true")
        sequence["scope"]["reset"] = reset_override
    work = _sequence_work(sequence)
    raw_out = Path(output)
    if raw_out.is_symlink():
        raise ValueError("sequence output symlinks are unsupported: " + str(output))
    destination = raw_out.resolve()
    if destination.exists():
        raise ValueError("sequence output already exists: " + str(destination))
    manifest, prov_fp, _ = _resolve_provenance(sequence, sources, None, provenance, extra_cflags)
    if manifest is not None and prov_fp is not None:
        sequence["compilation"] = {"provenance": prov_fp, "entrypoint": manifest["entrypoint"]}
    passes = 1 if sequence["scope"]["reset"] == "never" else 2
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(destination.parent)) as temporary:
        binary = Path(temporary) / "sequence_record"
        ok, error = _compile(
            sequence, sources, include_dirs or [], binary, passes=passes, record=True,
            extra_cflags=extra_cflags, sealed_manifest=manifest, timeout=timeout,
        )
        if not ok:
            return SequenceResult(ok=False, mode="record", error=error, bug_category="SEQUENCE_COMPILE_ERROR")
        steps, inputs, recorded, category, error = _run(
            binary, "verify", root, 1, timeout,
            environment=manifest["environment"] if manifest else None,
            expect_recorded=True,
        )
    if category:
        return SequenceResult(ok=False, mode="record", error=error, bug_category=category)
    try:
        sealed, trace_path = _seal_bundle(destination, sequence, root, steps, inputs, recorded, passes)
    except (OSError, ValueError) as error:
        return SequenceResult(ok=False, mode="record", error=str(error), bug_category="SEQUENCE_SEAL_FAILED")
    in_b, out_b = _expected_bytes_breakdown(sealed)
    return SequenceResult(
        ok=True, mode="record", sequence=sealed, parity_passed=True, correctness_eligible=True,
        steps=steps[:len(sealed["steps"])], work=work,
        limitations=[*sequence["limitations"], *_STANDARD_LIMITATIONS],
        compilation=sealed.get("compilation"),
        oracle_coverage={
            "passes_verified": passes,
            "steps_per_pass": len(sealed["steps"]),
            "timed_steps_per_pass": sum(1 for s in sealed["steps"] if s.get("timed", True)),
            "input_bytes_checked_per_pass": in_b,
            "output_bytes_checked_per_pass": out_b,
            "bytes_checked_per_pass": in_b + out_b,
            "total_bytes_checked": (in_b + out_b) * passes,
        },
        reset_policy={"reset": sealed["scope"]["reset"], "idempotent": sealed["scope"]["idempotent"]},
        coverage_declaration=sealed["scope"]["coverage"],
        trace_path=str(trace_path),
    )


def _read_bounded_regular_file(path: str | Path, limit: int) -> bytes:
    raw = Path(path)
    if raw.is_symlink():
        raise ValueError("corpus symlinks are unsupported: " + str(path))
    resolved = raw.resolve(strict=True)
    if not stat.S_ISREG(resolved.lstat().st_mode):
        raise ValueError("corpus is not a regular file: " + str(path))
    chunks: list[bytes] = []
    remaining = limit
    with resolved.open("rb") as stream:
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    return b"".join(chunks)


def record_call_sequence(sources: list[str | Path], *, call_expr: str,
                         headers: list[str] | None = None,
                         include_dirs: list[str | Path] | None = None,
                         corpus_path: str | Path | None = None,
                         output_capacity: int | None = None,
                         output: str | Path,
                         reset: str = "never",
                         extra_cflags: list[str] | None = None,
                         provenance: str | Path | None = None,
                         timeout: float = 60.0) -> SequenceResult:
    """Record a sealed pure-API sequence seeded with ``diff_tester._edge_corpora`` + optional corpus.

    When ``corpus_path`` is supplied, the 7 edge regimes are marked ``timed: false``
    so every edge case is verified in ``verify`` while ``iters`` benchmarks only
    the representative corpus without 7× tiny-buffer overhead.
    """
    match = re.match(r"(?:\s*\([^()]+\))*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", call_expr)
    if not match:
        raise ValueError("cannot infer C entrypoint identifier from call expression")
    entrypoint = match.group(1)
    hdrs = list(headers or [])
    if not hdrs:
        if provenance is not None:
            manifest = verify_compilation(provenance, timeout=timeout)
            sealed_files = set(manifest["files"])
            for rel in manifest["sources"]:
                cand_rel = str(Path(rel).with_suffix(".h"))
                cand_name = Path(rel).with_suffix(".h").name
                if cand_rel in sealed_files and cand_rel not in hdrs:
                    hdrs.append(cand_rel)
                elif (cand_name in sealed_files
                      or any(str(Path(inc) / cand_name) in sealed_files for inc in manifest["include_dirs"])):
                    if cand_name not in hdrs:
                        hdrs.append(cand_name)
        else:
            for sp in [Path(s).resolve() for s in sources]:
                cand_h = sp.with_suffix(".h")
                if cand_h.is_file() and cand_h.name not in hdrs:
                    hdrs.append(cand_h.name)

    has_corpus = bool(corpus_path)
    cases: list[tuple[str, bytes, bool]] = [(name, data, not has_corpus) for name, data in _edge_corpora()]
    if corpus_path:
        cases.append(("corpus", _read_bounded_regular_file(corpus_path, 16 * 1024 * 1024), True))

    with tempfile.TemporaryDirectory() as staging:
        stage = Path(staging)
        stage_in = stage / "inputs"
        stage_in.mkdir()
        steps = []
        for idx, (label, data, is_timed) in enumerate(cases):
            buf_path = stage_in / f"{idx:04d}-{label}.bin"
            buf_path.write_bytes(data)
            cap = output_capacity if output_capacity is not None else len(data) * 2 + 4096
            steps.append({
                "index": idx, "label": label, "timed": is_timed, "call": call_expr,
                "inputs": [{"name": "IN", "path": f"inputs/{buf_path.name}",
                            "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}],
                "outputs": [{"name": "OUT", "capacity": cap}],
                "work": {"bytes_per_operation": len(data), "operations": 1},
            })
        spec = {
            "version": VERSION, "kind": KIND, "complete": False,
            "scope": {
                "boundary": "c_api", "scheduling": "single_threaded_serialized",
                "oracle": "per-step", "reset": reset, "idempotent": True,
                "coverage": {"handles": False, "globals": [], "threads": False, "syscalls": False, "io": False},
            },
            "entrypoint": entrypoint, "includes": hdrs, "handles": [], "steps": steps,
            "limitations": ["Recorded from 7 diff_tester edge regimes"
                            + (" (verify-only) plus bounded corpus snapshot (timed)." if has_corpus else ".")],
        }
        spec_path = stage / "spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        return record_sequence(
            spec_path, sources, include_dirs=include_dirs, output=output,
            extra_cflags=extra_cflags, provenance=provenance, timeout=timeout,
        )


def replay_sequence(bundle: str | Path, sources: list[str | Path], *,
                    candidate_sources: list[str | Path] | None = None,
                    include_dirs: list[str | Path] | None = None,
                    rounds: int = 3, reps: int | None = None,
                    extra_cflags: list[str] | None = None,
                    provenance: str | Path | None = None,
                    control: bool = False,
                    wait_quiet_s: float = 0.0,
                    pin_cpu: int | str | list[int] | None = None,
                    timeout: float = 60.0) -> SequenceResult:
    """Replay a sealed sequence against the baseline and an optional candidate.

    - Without ``candidate_sources`` and ``control=False``: verifies baseline
      reproduces every sealed step oracle across reset passes (no timing).
    - Without ``candidate_sources`` and ``control=True``: verifies baseline, then
      runs a control-only baseline-vs-baseline A/A benchmark enforcing hardware
      PMU/residency/quiet/CV<=5%/[0.98, 1.02] across before, main, and after phases.
    - With ``candidate_sources``: verifies baseline, verifies candidate per-step
      oracles + reset passes + byte coverage, stages verified inputs into a
      private ``0700`` dir (zero startup SHA-256 dilution), runs calibrated ABBA
      under sanitized env, and re-verifies staged inputs afterward.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if reps is not None and (type(reps) is not int or not 1 <= reps <= MAX_REPS):
        raise ValueError(f"reps must be an integer in [1, {MAX_REPS}]")
    sequence, root = validate_sequence(bundle, require_expected=True)
    manifest, prov_fp, cand_replacements = _resolve_provenance(
        sequence, sources, candidate_sources, provenance, extra_cflags)
    passes = 1 if sequence["scope"]["reset"] == "never" else 2
    work = _sequence_work(sequence, timed_only=True)
    reset_policy = {"reset": sequence["scope"]["reset"], "idempotent": sequence["scope"]["idempotent"]}
    coverage_decl = sequence["scope"]["coverage"]
    limitations = [*sequence["limitations"], *_STANDARD_LIMITATIONS]
    if sequence["scope"]["reset"] != "never" and work["bytes_per_operation"] < 256 * 1024:
        limitations.append(
            "Reset overhead warning: timed sequence processes <256 KiB per handle reset; "
            "heavy context resets can dominate timed ABBA ratios."
        )
    compilation_info = ({"provenance": manifest["seal"]["sha256"],
                         "baseline_sha256": manifest["baseline_sha256"],
                         "entrypoint": manifest["entrypoint"]} if manifest else None)
    trace_path = str(root / sequence["trace"]["path"]) if "trace" in sequence else None

    def fail(mode: str, category: str, error: str, *, parity: bool | None = None,
             steps: list[dict[str, Any]] | None = None, abba: Any = None,
             oracle_cov: dict[str, Any] | None = None) -> SequenceResult:
        return SequenceResult(
            ok=False, mode=mode, sequence=sequence, parity_passed=parity,
            correctness_eligible=False, steps=steps, abba_result=abba,
            error=error, bug_category=category, work=work, limitations=limitations,
            compilation=compilation_info, oracle_coverage=oracle_cov,
            reset_policy=reset_policy, coverage_declaration=coverage_decl,
            trace_path=trace_path,
        )

    mode_label = "compare" if candidate_sources else ("control_only" if control else "verify")
    manifest_env = manifest["environment"] if manifest else None
    exec_env = _sanitized_env(manifest_env)
    with tempfile.TemporaryDirectory() as temporary:
        workspace = Path(temporary)
        base_bin, cand_bin = workspace / "sequence_base", workspace / "sequence_cand"
        ok, error = _compile(
            sequence, sources, include_dirs or [], base_bin, passes=passes,
            extra_cflags=extra_cflags, sealed_manifest=manifest, timeout=timeout,
        )
        if not ok:
            return fail(mode_label, "BASELINE_COMPILE_ERROR", error)
        base_steps, base_inputs, _, category, error = _run(
            base_bin, "verify", root, 1, timeout, environment=manifest_env)
        if category:
            return fail(mode_label, "BASELINE_" + category, error)
        try:
            mismatch, base_cov = _verify_pass_coverage(sequence, base_steps, base_inputs, passes)
        except ValueError as error:
            return fail(mode_label, "BASELINE_EXEC_FAILED", str(error))
        if mismatch:
            return fail(mode_label, "BASELINE_REPLAY_MISMATCH",
                        "baseline does not reproduce the sealed oracles", steps=mismatch[:16], oracle_cov=base_cov)

        if not candidate_sources and not control:
            return SequenceResult(
                ok=True, mode="verify", sequence=sequence, parity_passed=True,
                correctness_eligible=True, steps=base_steps[:len(sequence["steps"])],
                work=work, limitations=limitations, compilation=compilation_info,
                oracle_coverage=base_cov, reset_policy=reset_policy,
                coverage_declaration=coverage_decl, trace_path=trace_path,
            )

        staged_root = workspace / "staged_inputs"
        staged_records = _stage_verified_inputs(sequence, root, staged_root)
        chosen_reps = reps if reps is not None else _calibrate_reps(base_bin, staged_root, timeout, exec_env)

        if not candidate_sources:
            if prov_fp is not None:
                verify_compilation(prov_fp["path"])
            abba = run_abba_comparison(
                [str(base_bin), "iters", str(staged_root), str(chosen_reps)],
                [str(base_bin), "iters", str(staged_root), str(chosen_reps)],
                rounds=rounds, fixed_work=True, timeout_s=timeout,
                control=True, wait_quiet_s=wait_quiet_s, pin_cpu=pin_cpu,
                env=exec_env, baseline_label="baseline_a", candidate_label="baseline_b",
            )
            _reverify_staged_inputs(staged_records)
            hw_ok = (
                abba.pmu_ok and abba.residency_known and abba.quiet_for_timing
                and abba.min_pcore_share is not None and abba.min_pcore_share >= 0.90
                and abba.noise_cv_pct <= 5.0
            )
            ratios_ok = (0.98 <= abba.wall_speedup <= 1.02) and (0.98 <= abba.cycle_reduction_ratio <= 1.02)
            control_ok = abba.ok and hw_ok and ratios_ok
            if control_ok:
                cat, err_msg = "NONE", None
            elif not abba.ok:
                cat = abba.verdict if abba.verdict.startswith("CONTROL_") else "CONTROL_" + abba.verdict
                err_msg = "; ".join(abba.warnings) or abba.verdict
            elif not (abba.pmu_ok and abba.residency_known):
                cat = "CONTROL_HARDWARE_EVIDENCE_UNAVAILABLE"
                err_msg = "control-only A/A requires hardware PMU counters and core-residency evidence"
            elif not ratios_ok:
                cat = "CONTROL_OUT_OF_BAND"
                err_msg = (f"control-only main A/A ratio outside [0.98, 1.02] "
                           f"(wall={abba.wall_speedup:.4f}, cycles={abba.cycle_reduction_ratio:.4f})")
            else:
                cat = "CONTROL_NOISY"
                err_msg = (f"control-only main A/A failed quiet/residency/CV gate "
                           f"(quiet={abba.quiet_for_timing}, pcore={abba.min_pcore_share}, cv={abba.noise_cv_pct:.2f}%)")
            return SequenceResult(
                ok=control_ok, mode="control_only", sequence=sequence, parity_passed=True,
                correctness_eligible=True, steps=base_steps[:len(sequence["steps"])],
                abba_result=abba, work=work, limitations=limitations,
                error=err_msg, bug_category=cat, compilation=compilation_info,
                oracle_coverage=base_cov, reset_policy=reset_policy,
                coverage_declaration=coverage_decl, trace_path=trace_path,
            )

        ok, error = _compile(
            sequence, candidate_sources, include_dirs or [], cand_bin, passes=passes,
            extra_cflags=extra_cflags, sealed_manifest=manifest,
            sealed_replacements=cand_replacements, timeout=timeout,
        )
        if not ok:
            return fail("compare", "CANDIDATE_COMPILE_ERROR", error, parity=False)
        cand_steps, cand_inputs, _, category, error = _run(
            cand_bin, "verify", root, 1, timeout, environment=manifest_env)
        if category:
            return fail("compare", "CANDIDATE_" + category, error, parity=False)
        try:
            mismatch, cand_cov = _verify_pass_coverage(sequence, cand_steps, cand_inputs, passes)
        except ValueError as error:
            return fail("compare", "CANDIDATE_EXEC_FAILED", str(error), parity=False)
        if mismatch:
            return fail("compare", "VALUE_MISMATCH",
                        "candidate outputs differ from the sealed sequence",
                        parity=False, steps=mismatch[:16], oracle_cov=cand_cov)

        if prov_fp is not None:
            verify_compilation(prov_fp["path"])

        abba = run_abba_comparison(
            [str(base_bin), "iters", str(staged_root), str(chosen_reps)],
            [str(cand_bin), "iters", str(staged_root), str(chosen_reps)],
            rounds=rounds, fixed_work=True, timeout_s=timeout,
            control=control, wait_quiet_s=wait_quiet_s, pin_cpu=pin_cpu,
            env=exec_env, baseline_label="baseline", candidate_label="candidate",
        )
        _reverify_staged_inputs(staged_records)
        return SequenceResult(
            ok=abba.ok, mode="compare", sequence=sequence, parity_passed=True,
            correctness_eligible=True, steps=cand_steps[:len(sequence["steps"])],
            abba_result=abba, work=work, limitations=limitations,
            error=None if abba.ok else "; ".join(abba.warnings) or abba.verdict,
            bug_category="NONE" if abba.ok else ("CONTROL_FAILED" if abba.verdict == "CONTROL_FAILED" else "BENCHMARK_" + abba.verdict),
            compilation=compilation_info, oracle_coverage=cand_cov,
            reset_policy=reset_policy, coverage_declaration=coverage_decl,
            trace_path=trace_path,
        )
