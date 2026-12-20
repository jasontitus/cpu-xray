"""Zero-Boilerplate C/C++ Library Call Harness (`c_harness.py`).

Solves the workload-mismatch and whole-library ABI gap identified on C libraries like `lz4`:
  - Compiles an allocation-free, single-threaded C/C++ micro-driver around ANY library call
    expression over `(IN, IN_LEN, OUT, OUT_CAP)` — e.g.:
      `LZ4_compress_HC((const char*)IN, (char*)OUT, (int)IN_LEN, (int)OUT_CAP, 1)`
  - Mode 1 (`discover`): Profiles that exact API entry point + corpus with PMU counters and
    1 ms DWARF stack sampling (`LZ4MID_compress` surfaces directly instead of CLI frame/MT wrappers).
  - Mode 2 (`compare`): Given baseline vs. candidate source files, verifies 7 canary-guarded
    edge-case regimes + optional real `--corpus` file (checking either byte-identical output or
    a custom `--verify-call` roundtrip + ratio delta), then runs palindromic ABBA PMU timing!
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import sys
import shutil
import subprocess
import tempfile
from typing import Any

from .hotspot import HotspotReport, discover_hotspots_live
from .profiler import ABBAResult, _exec_runner, run_abba_comparison
from .diff_tester import (
    _capacity_provenance, _c_case_declarations, _edge_corpora,
    _exact_capacity_checks, _probe, _stress_lengths, _c_stress_mode, _SANITIZER_FLAGS,
)


_HARNESS_BAD_EXPR_TOKENS = (";", "{", "}", "#", "\n", "\r", "\x00", "<%", "%>", "%:", "??")
_MAX_OUTPUT_CAPACITY = 256 * 1024 * 1024


def _validate_harness_expr(expr: str, label: str) -> None:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError(f"{label} must be a non-empty C expression")
    for token in _HARNESS_BAD_EXPR_TOKENS:
        if token in expr:
            raise ValueError(f"{label} contains forbidden syntax: {token!r}")


def _validate_harness_headers(headers: list[str], *, allow_absolute: bool = True) -> None:
    for h in headers:
        if not isinstance(h, str) or not h or any(c in h for c in ("\n", "\r", "\x00", '"')):
            raise ValueError(f"invalid header name: {h!r}")
        inner = h[1:-1] if (h.startswith("<") and h.endswith(">")) else h
        if ".." in Path(inner).parts or "<" in inner or ">" in inner:
            raise ValueError(f"invalid header path: {h!r}")
        if not allow_absolute and inner.startswith("/"):
            raise ValueError(f"absolute header paths are unsupported under sealed provenance: {h!r}")


def _render_c_api_driver(
    headers: list[str],
    call_expr: str,
    verify_call_expr: str | None = None,
    output_capacity: int | None = None,
    *,
    allow_absolute_headers: bool = True,
) -> str:
    _validate_harness_headers(headers, allow_absolute=allow_absolute_headers)
    _validate_harness_expr(call_expr, "call_expr")
    if verify_call_expr is not None:
        _validate_harness_expr(verify_call_expr, "verify_call_expr")
    if output_capacity is not None and (type(output_capacity) is not int or not 0 <= output_capacity <= _MAX_OUTPUT_CAPACITY):
        raise ValueError(f"output_capacity must be an integer in [0, {_MAX_OUTPUT_CAPACITY}]")
    inc_lines = "\n".join(
        f'#include <{h[1:-1]}>' if (h.startswith("<") and h.endswith(">")) else f'#include "{h}"'
        for h in headers
    )
    capacity_expr = str(output_capacity) if output_capacity is not None else "IN_LEN * 2 + 4096"
    stress_cap = str(output_capacity) if output_capacity is not None else "n * 2 + 4096"
    stress = _c_stress_mode("byte_transform", output_capacity,
                            f"run_single_case_ex(name, inp, n, stdout, {stress_cap}, (uint8_t)seed, offset, 0, NULL, NULL, NULL)")
    verify_block = ""
    if verify_call_expr:
        verify_block = f"""
    {{
        if (IN_LEN > SIZE_MAX - 64) {{ free(in_backing); free(backing); return 8; }}
        uint8_t *verify_backing = (uint8_t *)malloc(IN_LEN + 64);
        if (!verify_backing) {{ free(in_backing); free(backing); return 8; }}
        memset(verify_backing, 0x5A, IN_LEN + 64);
        memset(verify_backing, 0xDE, 32);
        memset(verify_backing + 32 + IN_LEN, 0xEF, 32);
        uint8_t *VERIFY_BUF = verify_backing + 32;
        int64_t v_ret = (int64_t)({verify_call_expr});
        for (size_t i = 0; i < 32; i++) {{
            if (verify_backing[i] != 0xDE || verify_backing[32 + IN_LEN + i] != 0xEF ||
                backing[out_pre + OUT_CAP + i] != 0xEF) {{
                fprintf(stderr, "CANARY_OOB case=%s stage=verify len=%zu\\n", name, IN_LEN);
                free(verify_backing); free(in_backing); free(backing); return 4;
            }}
        }}
        for (size_t i = 0; i < out_pre; i++) {{
            if (backing[i] != 0xDE) {{
                fprintf(stderr, "CANARY_OOB case=%s stage=verify len=%zu\\n", name, IN_LEN);
                free(verify_backing); free(in_backing); free(backing); return 4;
            }}
        }}
        if (v_ret < 0 || (size_t)v_ret != IN_LEN || memcmp(VERIFY_BUF, IN, IN_LEN) != 0) {{
            fprintf(stderr, "ROUNDTRIP_FAIL case=%s len=%zu ret=%lld v_ret=%lld\\n", name, IN_LEN, (long long)RET, (long long)v_ret);
            free(verify_backing);
            free(in_backing);
            free(backing);
            return 3;
        }}
        free(verify_backing);
    }}
"""

    return f"""
#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
{inc_lines}
{_c_case_declarations()}

static uint64_t monotonic_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}}

static int run_single_case_ex(const char *name, const uint8_t *RAW_IN, size_t IN_LEN, FILE *digest_out,
                              size_t OUT_CAP, uint8_t fill, size_t in_off, size_t out_off,
                              uint8_t **saved_out, int64_t *saved_ret, uint64_t *saved_fnv) {{
    if (in_off > 15 || out_off > 15 || OUT_CAP > SIZE_MAX - 128 || IN_LEN > SIZE_MAX - 128) return 8;
    size_t in_pre = 32u + in_off;
    uint8_t *in_backing = (uint8_t *)malloc(in_pre + IN_LEN);
    uint8_t *backing = (uint8_t *)malloc(OUT_CAP + 96);
    if (!in_backing || !backing) {{ free(in_backing); free(backing); return 2; }}
    int exact_in_end = 1;
    if ((((uintptr_t)in_backing + in_pre) & 15u) != in_off) {{
        free(in_backing);
        in_backing = (uint8_t *)malloc(IN_LEN + 96);
        if (!in_backing) {{ free(backing); return 2; }}
        size_t in_pad = (16u - (size_t)(((uintptr_t)in_backing + 32u) & 15u)) & 15u;
        in_pre = 32u + in_pad + in_off;
        exact_in_end = 0;
    }}
    memset(in_backing, 0xDE, in_pre);
    if (IN_LEN) memcpy(in_backing + in_pre, RAW_IN, IN_LEN);
    if (!exact_in_end) memset(in_backing + in_pre + IN_LEN, 0xEF, 32);
    const uint8_t *IN = in_backing + in_pre;

    size_t out_pad = (16u - (size_t)(((uintptr_t)backing + 32u) & 15u)) & 15u;
    size_t out_pre = 32u + out_pad + out_off;
    memset(backing, fill, out_pre + OUT_CAP + 32u);
    memset(backing, 0xDE, out_pre);
    memset(backing + out_pre + OUT_CAP, 0xEF, 32);
    uint8_t *OUT = backing + out_pre;

    int64_t RET = (int64_t)({call_expr});
    for (size_t i = 0; i < in_pre; i++) {{
        if (in_backing[i] != 0xDE) {{
            fprintf(stderr, "CANARY_OOB case=%s stage=input_pre len=%zu\\n", name, IN_LEN);
            free(in_backing); free(backing); return 4;
        }}
    }}
    if (!exact_in_end) {{
        for (size_t i = 0; i < 32; i++) {{
            if (in_backing[in_pre + IN_LEN + i] != 0xEF) {{
                fprintf(stderr, "CANARY_OOB case=%s stage=input_post len=%zu\\n", name, IN_LEN);
                free(in_backing); free(backing); return 4;
            }}
        }}
    }}
    if (IN_LEN && memcmp(IN, RAW_IN, IN_LEN) != 0) {{
        fprintf(stderr, "INPUT_MUTATED case=%s len=%zu\\n", name, IN_LEN);
        free(in_backing); free(backing); return 7;
    }}
    for (size_t i = 0; i < out_pre; i++) {{
        if (backing[i] != 0xDE) {{
            fprintf(stderr, "CANARY_OOB case=%s len=%zu\\n", name, IN_LEN);
            free(in_backing); free(backing); return 4;
        }}
    }}
    for (size_t i = 0; i < 32; i++) {{
        if (backing[out_pre + OUT_CAP + i] != 0xEF) {{
            fprintf(stderr, "CANARY_OOB case=%s len=%zu\\n", name, IN_LEN);
            free(in_backing); free(backing); return 4;
        }}
    }}
    if (RET < 0 || (size_t)RET > OUT_CAP) {{
        fprintf(stderr, "BAD_RET case=%s len=%zu ret=%lld cap=%zu\\n", name, IN_LEN, (long long)RET, OUT_CAP);
        free(in_backing); free(backing);
        return 5;
    }}
{verify_block}
    /* FNV-1a 64-bit hash of emitted bytes `OUT[0..RET]` for byte-exactness comparison */
    uint64_t h = 14695981039346656037ULL;
    for (int64_t i = 0; i < RET; i++) {{
        h ^= (uint64_t)OUT[i];
        h *= 1099511628211ULL;
    }}
    if (saved_ret) *saved_ret = RET;
    if (saved_fnv) *saved_fnv = h;
    if (saved_out) {{
        *saved_out = (uint8_t *)malloc(RET > 0 ? (size_t)RET : 1);
        if (!*saved_out) {{ free(in_backing); free(backing); return 8; }}
        if (RET > 0) memcpy(*saved_out, OUT, (size_t)RET);
    }}
    if (digest_out) {{
        fprintf(digest_out, "CASE:%s|in=%zu|ret=%lld|fnv=%016llx|data=", name, IN_LEN, (long long)RET, (unsigned long long)h);
        for (int64_t i = 0; i < RET; i++) fprintf(digest_out, "%02x", OUT[i]);
        fprintf(digest_out, "\\n");
    }}
    free(in_backing);
    free(backing);
    return 0;
}}

static int run_single_case(const char *name, const uint8_t *IN, size_t IN_LEN, FILE *digest_out, size_t OUT_CAP, uint8_t fill) {{
    return run_single_case_ex(name, IN, IN_LEN, digest_out, OUT_CAP, fill, 0, 0, NULL, NULL, NULL);
}}

static int run_unaligned_pair(const char *base_name, const uint8_t *IN, size_t IN_LEN, size_t OUT_CAP, size_t in_off, size_t out_off) {{
    char tag[96];
    snprintf(tag, sizeof(tag), "%s_unaligned_in%zu_out%zu", base_name, in_off, out_off);
    uint8_t *out_a = NULL, *out_b = NULL;
    int64_t ret_a = 0, ret_b = 0;
    uint64_t fnv_a = 0, fnv_b = 0;
    int rc = run_single_case_ex(tag, IN, IN_LEN, NULL, OUT_CAP, 0xA5, in_off, out_off, &out_a, &ret_a, &fnv_a);
    if (rc) {{ free(out_a); return rc; }}
    rc = run_single_case_ex(tag, IN, IN_LEN, NULL, OUT_CAP, 0x5A, in_off, out_off, &out_b, &ret_b, &fnv_b);
    if (rc) {{ free(out_a); free(out_b); return rc; }}
    if (ret_a != ret_b || fnv_a != fnv_b || (ret_a > 0 && memcmp(out_a, out_b, (size_t)ret_a) != 0)) {{
        fprintf(stderr, "UNWRITTEN_POISON case=%s len=%zu ret_a=%lld ret_b=%lld\\n", tag, IN_LEN, (long long)ret_a, (long long)ret_b);
        free(out_a); free(out_b); return 6;
    }}
    fprintf(stdout, "CASE:%s|in=%zu|ret=%lld|fnv=%016llx|data=", tag, IN_LEN, (long long)ret_a, (unsigned long long)fnv_a);
    for (int64_t i = 0; i < ret_a; i++) fprintf(stdout, "%02x", out_a[i]);
    fprintf(stdout, "\\n");
    free(out_a); free(out_b);
    return 0;
}}

static uint8_t *load_file_or_synth(const char *path, size_t max_bytes, size_t *out_len) {{
    if (path && path[0]) {{
        FILE *f = fopen(path, "rb");
        if (!f) {{
            perror("CORPUS_READ_FAILED fopen");
            exit(10);
        }}
        if (fseek(f, 0, SEEK_END) != 0) {{ perror("CORPUS_READ_FAILED seek"); fclose(f); exit(10); }}
        long sz = ftell(f);
        if (sz < 0) {{ perror("CORPUS_READ_FAILED size"); fclose(f); exit(10); }}
        if (fseek(f, 0, SEEK_SET) != 0) {{ perror("CORPUS_READ_FAILED rewind"); fclose(f); exit(10); }}
        size_t n = ((size_t)sz > max_bytes) ? max_bytes : (size_t)sz;
        uint8_t *buf = (uint8_t *)malloc(n ? n : 1);
        if (!buf) {{ fclose(f); exit(8); }}
        size_t got = fread(buf, 1, n, f);
        if (got != n || ferror(f)) {{
            fprintf(stderr, "CORPUS_READ_FAILED expected=%zu got=%zu\\n", n, got);
            free(buf); fclose(f); exit(10);
        }}
        fclose(f);
        *out_len = got;
        return buf;
    }}
    size_t n = 262144;
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) exit(8);
    const char *phrase = "LZ4_compress_HC mid hash4 hash8 latency cache benchmark stream ";
    size_t plen = strlen(phrase);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < n; i++) {{
        if ((i & 127) < 88) buf[i] = (uint8_t)phrase[i % plen];
        else {{ rng = rng * 6364136223846793005ULL + 1ULL; buf[i] = (uint8_t)(rng >> 32); }}
    }}
    *out_len = n;
    return buf;
}}

int main(int argc, char **argv) {{
    const char *mode = (argc >= 2) ? argv[1] : "spin";
    const char *corpus_path = (argc >= 3) ? argv[2] : "";
    double param = (argc >= 4) ? atof(argv[3]) : 1.0;

    if (strcmp(mode, "verify_unaligned") == 0) {{
        static const struct {{ size_t case_idx; size_t in_off; size_t out_off; }} specs[] = {{
            {{2, 1, 3}}, {{3, 1, 1}}, {{3, 0, 4}}, {{3, 3, 5}}, {{4, 8, 0}}, {{4, 1, 3}}, {{6, 7, 1}}
        }};
        for (size_t si = 0; si < sizeof(specs) / sizeof(specs[0]); si++) {{
            size_t ci = specs[si].case_idx;
            size_t IN_LEN = cases[ci].len;
            if (IN_LEN > (SIZE_MAX - 4096) / 2) return 8;
            size_t cap = {capacity_expr};
            int rc = run_unaligned_pair(cases[ci].name, cases[ci].ptr, IN_LEN, cap, specs[si].in_off, specs[si].out_off);
            if (rc != 0) return rc;
        }}
        if (corpus_path && corpus_path[0]) {{
            size_t clen = 0;
            uint8_t *cbuf = load_file_or_synth(corpus_path, 16ULL * 1024ULL * 1024ULL, &clen);
            size_t IN_LEN = clen;
            if (IN_LEN > (SIZE_MAX - 4096) / 2) {{ free(cbuf); return 8; }}
            size_t cap = {capacity_expr};
            int rc = run_unaligned_pair("corpus", cbuf, clen, cap, 1, 3);
            free(cbuf);
            if (rc != 0) return rc;
        }}
        return 0;
    }}
{stress}
    if (strcmp(mode, "verify") == 0) {{
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {{
            if (argc > 4 && strcmp(argv[4], cases[i].name)) continue;
            size_t IN_LEN = cases[i].len;
            if (argc <= 3 && IN_LEN > (SIZE_MAX - 4096) / 2) return 8;
            size_t cap = argc > 3 ? (size_t)strtoull(argv[3], NULL, 10) : {capacity_expr};
            int rc = run_single_case(cases[i].name, cases[i].ptr, IN_LEN, stdout, cap, 0xA5);
            if (rc != 0) return rc;
        }}
        if (corpus_path && corpus_path[0] && (argc <= 4 || !strcmp(argv[4], "corpus"))) {{
            size_t clen = 0;
            uint8_t *cbuf = load_file_or_synth(corpus_path, 16ULL * 1024ULL * 1024ULL, &clen);
            size_t IN_LEN = clen;
            if (argc <= 3 && IN_LEN > (SIZE_MAX - 4096) / 2) {{ free(cbuf); return 8; }}
            size_t cap = argc > 3 ? (size_t)strtoull(argv[3], NULL, 10) : {capacity_expr};
            int rc = run_single_case("corpus", cbuf, clen, stdout, cap, 0xA5);
            free(cbuf);
            if (rc != 0) return rc;
        }}
        return 0;
    }}

    /* `spin` (duration seconds) or `iters` (fixed iteration count for ABBA) */
    size_t IN_LEN = 0;
    uint8_t *IN = load_file_or_synth(corpus_path, 16ULL * 1024ULL * 1024ULL, &IN_LEN);
    if (IN_LEN > (SIZE_MAX - 4096) / 2) {{ free(IN); return 8; }}
    size_t OUT_CAP = {capacity_expr};
    if (strcmp(mode, "verify_bench") == 0) {{
        int rc = run_single_case("benchmark", IN, IN_LEN, stdout, OUT_CAP, 0);
        free(IN); return rc;
    }}
    uint8_t *OUT = (uint8_t *)calloc(OUT_CAP ? OUT_CAP : 1, 1);
    if (!OUT) {{ free(IN); return 8; }}

    /* Keep inlined/header-only calls and their output stores observable without a timed checksum. */
    __asm__ __volatile__("" : : "r"(IN), "r"(OUT) : "memory");
    volatile int64_t sink = (int64_t)({call_expr});
    __asm__ __volatile__("" : : "r"(OUT) : "memory");

    if (strcmp(mode, "iters") == 0) {{
        long long reps = (param >= 1.0 && param <= 2147483647.0) ? (long long)param : 1;
        for (long long r = 0; r < reps; r++) {{
            __asm__ __volatile__("" : : "r"(IN), "r"(OUT) : "memory");
            int64_t RET = (int64_t)({call_expr});
            __asm__ __volatile__("" : : "r"(OUT) : "memory");
            sink ^= RET;
        }}
    }} else {{
        uint64_t dur_ns = (uint64_t)((param > 0.05 ? param : 1.0) * 1e9);
        uint64_t t0 = monotonic_ns();
        uint64_t loops = 0;
        while ((monotonic_ns() - t0) < dur_ns) {{
            __asm__ __volatile__("" : : "r"(IN), "r"(OUT) : "memory");
            int64_t RET = (int64_t)({call_expr});
            __asm__ __volatile__("" : : "r"(OUT) : "memory");
            sink ^= RET;
            loops++;
        }}
        fprintf(stderr, "loops=%llu sink=%lld\\n", (unsigned long long)loops, (long long)sink);
    }}
    if (sink == 0x7FFFFFFFFFFFFFFFLL) printf("%lld\\n", (long long)sink);
    free(OUT);
    free(IN);
    return 0;
}}
"""


@dataclass
class CHarnessResult:
    ok: bool
    mode: str
    call_expr: str
    hotspot_report: HotspotReport | None = None
    parity_passed: bool | None = None
    byte_identical: bool | None = None
    case_digests_base: list[dict[str, Any]] = field(default_factory=list)
    case_digests_cand: list[dict[str, Any]] = field(default_factory=list)
    abba_result: ABBAResult | None = None
    corpus_throughput_base_mbs: float | None = None
    corpus_throughput_cand_mbs: float | None = None
    error: str | None = None
    bug_category: str = "NONE"
    capacity_provenance: dict[str, Any] = field(default_factory=dict)
    exact_capacity_available: bool | None = None
    exact_capacity_probes: list[dict[str, Any]] = field(default_factory=list)
    compilation_provenance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compile_driver(
    driver_text: str,
    driver_name: str,
    sources: list[str | Path],
    include_dirs: list[str | Path],
    out_bin: Path,
    *,
    extra_cflags: list[str] | None = None,
    compiler: str | None = None,
    base_flags: list[str] | None = None,
    link_flags: list[str] | None = None,
    environment: dict[str, str] | None = None,
    sealed_manifest: dict[str, Any] | None = None,
    sealed_replacements: dict[str, Path] | None = None,
    driver_defines: list[str] | None = None,
    sanitize: bool = False,
    timeout: float = 45.0,
) -> tuple[bool, str]:
    """Compile one generated driver plus implementation sources into a binary.

    When ``sealed_manifest`` is provided (must be ``mode == "objects"``):
      - stages a fresh frozen workspace strictly from the verified sealed files
        (with ``sealed_replacements`` substituted for candidates) and verifies
        every staged SHA-256 against the sealed tree;
      - compiles library TUs with exact sealed compiler, flags, ``include_dirs``,
        and sanitized environment, verifying every depfile includes its source
        and stays inside the sealed dependency closure;
      - compiles the generated driver TU with driver-owned flags (never library
        ``-W*``/``-Werror``/``-std=*``) inside the workspace and verifies its
        depfile stays within workspace + toolchain headers;
      - links with sealed ``link_inputs``, ``link_flags``, and sanitized env.
    """
    from .compilation import (
        _DEP_TARGET, _check_build_dependencies, _copy_into, _dependencies,
        _driver_abi_flags, _link_relevant_flags, _sanitized_env, validate_flags,
    )

    compile_timeout = max(1.0, float(timeout))
    if sealed_manifest is not None:
        if sanitize:
            raise ValueError("Cannot change the flags of a sealed compilation")
        if sealed_manifest.get("mode") != "objects":
            raise ValueError("driver-linked c-harness/sequence requires an objects-mode sealed compilation (mode='objects')")
        if extra_cflags:
            raise ValueError("extra_cflags cannot be combined with a sealed compilation provenance")
        ws = out_bin.parent / f"{driver_name}_sealed_ws"
        ws.mkdir(parents=True, exist_ok=False)
        for inc in sealed_manifest["include_dirs"]:
            (ws / inc).mkdir(parents=True, exist_ok=True)
        budget = [0]
        for name, record in sealed_manifest["files"].items():
            staged = _copy_into(Path(record["path"]), ws / name, budget=budget)
            if staged["sha256"] != record["sha256"]:
                raise ValueError("sealed file changed while staging workspace: " + name)
        if sealed_replacements:
            for name, path in sorted(sealed_replacements.items()):
                _copy_into(path, ws / name, budget=budget)
        sealed_sources = list(sealed_manifest["sources"])
        is_cpp = any(Path(name).suffix in (".cc", ".cpp", ".cxx", ".mm") for name in sealed_sources)
        cc = sealed_manifest["compiler"]["path"]
        driver_ext = ".cpp" if is_cpp else ".c"
        driver_path = out_bin.parent / f"{driver_name}{driver_ext}"
        driver_path.write_text(driver_text, encoding="utf-8")
        common_flags = list(sealed_manifest["compile_flags"])
        sealed_inc = [f"-I{inc}" for inc in sealed_manifest["include_dirs"]]
        env = _sanitized_env(sealed_manifest["environment"])

        tu_objs: list[str] = []
        depfiles: list[Path] = []
        for idx_tu, name in enumerate(sealed_sources):
            obj_p = out_bin.parent / f"{out_bin.name}_tu_{idx_tu}_{Path(name).stem}.o"
            dep_p = out_bin.parent / f"{out_bin.name}_tu_{idx_tu}_{Path(name).stem}.d"
            c_proc = _exec_runner(
                [cc, *common_flags, *sealed_inc, "-MD", "-MF", str(dep_p), "-MT", _DEP_TARGET,
                 "-c", name, "-o", str(obj_p)],
                compile_timeout, cwd=ws, env=env,
            )
            if c_proc.returncode != 0:
                return False, c_proc.stderr.strip()[-600:]
            src_resolved = str((ws / name).resolve())
            if src_resolved not in _dependencies(dep_p, ws):
                raise ValueError("compiler dependency rule omits sealed source: " + name)
            tu_objs.append(str(obj_p))
            depfiles.append(dep_p)
        _check_build_dependencies(ws, depfiles, sealed_manifest)

        driver_cc = cc
        if is_cpp and Path(cc).name == "clang":
            sibling_cxx = Path(cc).with_name("clang++")
            if sibling_cxx.is_file():
                driver_cc = str(sibling_cxx)
        elif not is_cpp and Path(cc).name in ("clang++", "g++"):
            sibling_c = Path(cc).with_name("clang" if Path(cc).name == "clang++" else "gcc")
            if sibling_c.is_file():
                driver_cc = str(sibling_c)
        driver_inc_dirs: list[str] = []
        seen_d: set[str] = set()
        for d in [ws, *(ws / inc for inc in sealed_manifest["include_dirs"]),
                  *((ws / name).parent for name in sealed_sources)]:
            ds = str(d.resolve())
            if ds not in seen_d:
                seen_d.add(ds)
                driver_inc_dirs.extend(["-I", ds])
        driver_flags = [
            "-O2", "-g", "-std=gnu++17" if is_cpp else "-std=gnu11",
            *_driver_abi_flags(common_flags),
            *(driver_defines or []),
            *driver_inc_dirs,
        ]
        drv_obj = out_bin.parent / f"{out_bin.name}_driver.o"
        drv_dep = out_bin.parent / f"{out_bin.name}_driver.d"
        d_proc = _exec_runner(
            [driver_cc, *driver_flags, "-MD", "-MF", str(drv_dep), "-MT", _DEP_TARGET,
             "-c", str(driver_path), "-o", str(drv_obj)],
            compile_timeout, cwd=ws, env=env,
        )
        if d_proc.returncode != 0:
            return False, d_proc.stderr.strip()[-600:]
        _check_build_dependencies(
            ws, [drv_dep], sealed_manifest,
            extra_allowed={str(driver_path.resolve())},
            allow_toolchain_headers=True,
        )

        sealed_link_inputs = [str((ws / item).resolve()) for item in sealed_manifest["link_inputs"]]
        link_cc = driver_cc if is_cpp else cc
        extra_cpp_lib: list[str] = []
        if is_cpp and Path(link_cc).name in ("clang", "gcc"):
            extra_cpp_lib = ["-lc++"] if sys.platform == "darwin" else ["-lstdc++"]
        proc = _exec_runner(
            [link_cc, *_link_relevant_flags(common_flags), str(drv_obj), *tu_objs,
             *sealed_link_inputs, *sealed_manifest["link_flags"], *extra_cpp_lib,
             "-o", str(out_bin)],
            compile_timeout, env=env,
        )
        if proc.returncode != 0:
            return False, proc.stderr.strip()[-600:]
        return True, ""

    if extra_cflags:
        validate_flags(extra_cflags, "extra_cflags", kind="compile")
    src_paths = [Path(s).resolve() for s in sources]
    is_cpp = any(p.suffix in (".cc", ".cpp", ".cxx") for p in src_paths)
    cc = compiler or shutil.which("clang++" if is_cpp else "clang") or (
        "/usr/bin/clang++" if is_cpp else "/usr/bin/clang")
    driver_ext = ".cpp" if is_cpp else ".c"
    driver_path = out_bin.parent / f"{driver_name}{driver_ext}"
    driver_path.write_text(driver_text, encoding="utf-8")

    inc_flags: list[str] = []
    seen_inc: set[str] = set()
    for d in list(include_dirs) + [p.parent for p in src_paths]:
        ds = str(Path(d).resolve())
        if ds not in seen_inc:
            seen_inc.add(ds)
            inc_flags.extend(["-I", ds])

    if base_flags is None:
        lib_base = ["-O3", "-g", *(["-std=c++17"] if is_cpp else [])]
    else:
        lib_base = list(base_flags)
        if is_cpp and not any(flag.startswith("-std=") for flag in lib_base):
            lib_base.append("-std=c++17")
    lib_flags = [*lib_base, *inc_flags, *(extra_cflags or [])]
    driver_flags = [
        "-O2", "-g", "-std=gnu++17" if is_cpp else "-std=gnu11",
        *_driver_abi_flags([*lib_base, *(extra_cflags or [])]),
        *(driver_defines or []),
        *inc_flags,
    ]
    if sanitize:
        lib_flags.extend(_SANITIZER_FLAGS)
        driver_flags.extend(_SANITIZER_FLAGS)
        link_flags = [*(link_flags or []), "-fsanitize=address,undefined"]
    env = _sanitized_env(environment) if environment is not None else None

    # Compile via `.o` object files in `out_bin.parent` so macOS `atos -i` / `sample` retain full DWARF inline info!
    obj_paths: list[str] = []
    for idx_tu, tu in enumerate([driver_path, *src_paths]):
        obj_p = out_bin.parent / f"{out_bin.name}_{idx_tu}_{tu.stem}.o"
        tu_flags = driver_flags if idx_tu == 0 else lib_flags
        c_proc = _exec_runner([cc, *tu_flags, "-c", str(tu), "-o", str(obj_p)], compile_timeout, env=env)
        if c_proc.returncode != 0:
            return False, c_proc.stderr.strip()[-600:]
        obj_paths.append(str(obj_p))

    proc = _exec_runner(
        [cc, *_link_relevant_flags(lib_base), *obj_paths, *(link_flags or []), "-o", str(out_bin)],
        compile_timeout, env=env,
    )
    if proc.returncode != 0:
        error = proc.stderr.strip()[-600:]
        if "undefined reference" in proc.stderr or "Undefined symbols" in proc.stderr:
            given = {p.resolve() for p in src_paths}
            assembly = sorted({str(a) for p in src_paths for a in p.parent.glob("*.S") if a.resolve() not in given})
            if assembly:
                error += ("\nHint: unresolved symbols may be defined in assembly sources next to the inputs; "
                          "pass them as additional sources: " + " ".join(assembly[:6]))
        return False, error
    return True, ""


def _compile_harness_binary(
    sources: list[str | Path],
    include_dirs: list[str | Path],
    headers: list[str],
    call_expr: str,
    verify_call_expr: str | None,
    out_bin: Path,
    extra_cflags: list[str] | None = None,
    output_capacity: int | None = None,
    *,
    sealed_manifest: dict[str, Any] | None = None,
    sealed_replacements: dict[str, Path] | None = None,
    sanitize: bool = False,
    timeout: float = 45.0,
) -> tuple[bool, str]:
    return _compile_driver(
        _render_c_api_driver(
            headers, call_expr, verify_call_expr, output_capacity,
            allow_absolute_headers=sealed_manifest is None,
        ),
        out_bin.name, sources, include_dirs, out_bin, extra_cflags=extra_cflags,
        sealed_manifest=sealed_manifest, sealed_replacements=sealed_replacements,
        timeout=timeout, sanitize=sanitize,
    )

def run_c_api_harness(
    sources: list[str | Path],
    *,
    call_expr: str = "",
    headers: list[str] | None = None,
    include_dirs: list[str | Path] | None = None,
    corpus_path: str | Path | None = None,
    candidate_sources: list[str | Path] | None = None,
    verify_call_expr: str | None = None,
    sample_seconds: int = 1,
    abba_rounds: int = 3,
    extra_cflags: list[str] | None = None,
    output_capacity: int | None = None,
    timeout_seconds: float = 30,
    sequence_path: str | Path | None = None,
    record_output: str | Path | None = None,
    sequence_reps: int | None = None,
    reset_policy: str | None = None,
    provenance: str | Path | None = None,
    control: bool = False,
    wait_quiet_s: float = 0.0,
    pin_cpu: int | str | list[int] | None = None,
    check_unaligned: bool = False,
) -> Any:
    """Compile a zero-boilerplate C/C++ driver for `call_expr` and run live hotspot discovery and/or ABBA diff-verification.

    With ``sequence_path`` the call is a sealed call-sequence bundle (or an
    unsealed recording spec when ``record_output`` is set). With ``call_expr``
    and ``record_output``, records a sealed sequence seeded with the 7
    ``diff_tester`` edge regimes plus the optional corpus.
    """
    if sequence_path is not None and call_expr:
        raise ValueError("sequence_path and call_expr are mutually exclusive")
    if sequence_path is not None:
        if check_unaligned:
            raise ValueError("--check-unaligned cannot be combined with --sequence")
        from .sequence import record_sequence, replay_sequence

        if any((corpus_path, verify_call_expr, headers, output_capacity is not None)):
            raise ValueError("--sequence cannot be combined with --corpus, --verify-call, --headers, or --output-capacity")
        if record_output is not None:
            return record_sequence(
                sequence_path, sources, include_dirs=include_dirs, output=record_output,
                extra_cflags=extra_cflags, provenance=provenance, reset_override=reset_policy,
                timeout=timeout_seconds,
            )
        return replay_sequence(
            sequence_path, sources, candidate_sources=candidate_sources,
            include_dirs=include_dirs, rounds=abba_rounds, reps=sequence_reps,
            extra_cflags=extra_cflags, provenance=provenance, control=control,
            wait_quiet_s=wait_quiet_s, pin_cpu=pin_cpu, timeout=timeout_seconds,
        )
    if not call_expr:
        raise ValueError("call_expr or sequence_path is required")
    if record_output is not None:
        if check_unaligned:
            raise ValueError("--check-unaligned cannot be combined with --record")
        from .sequence import record_call_sequence

        return record_call_sequence(
            sources, call_expr=call_expr, headers=headers, include_dirs=include_dirs,
            corpus_path=corpus_path, output_capacity=output_capacity, output=record_output,
            reset=reset_policy or "never", extra_cflags=extra_cflags, provenance=provenance,
            timeout=timeout_seconds,
        )

    capacity_prov = _capacity_provenance(output_capacity)
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    probes: list[dict[str, Any]] = []
    sealed_manifest: dict[str, Any] | None = None
    cand_replacements: dict[str, Path] | None = None
    compilation_info: dict[str, Any] | None = None
    run_env: dict[str, str] | None = None
    if provenance is not None:
        from .compilation import _sanitized_env, verify_compilation, verify_source_matches_sealed

        if extra_cflags:
            raise ValueError("extra_cflags cannot be combined with a sealed compilation provenance")
        sealed_manifest = verify_compilation(provenance, timeout=timeout_seconds)
        if sealed_manifest.get("mode") != "objects":
            raise ValueError("driver-linked c-harness requires an objects-mode sealed compilation (mode='objects')")
        if not re.search(rf"\b{re.escape(sealed_manifest['entrypoint'])}\s*\(", call_expr):
            raise ValueError(
                f"call_expr must invoke the sealed entrypoint {sealed_manifest['entrypoint']!r}"
            )
        verify_source_matches_sealed(
            sealed_manifest, sources, require_identical=True, require_complete=True)
        if candidate_sources:
            cand_replacements = verify_source_matches_sealed(
                sealed_manifest, candidate_sources, require_identical=False, require_complete=False)
        run_env = _sanitized_env(sealed_manifest["environment"])
        compilation_info = {
            "provenance_path": str(Path(provenance).resolve()),
            "seal_sha256": sealed_manifest["seal"]["sha256"],
            "baseline_sha256": sealed_manifest["baseline_sha256"],
            "compiler": sealed_manifest["compiler"]["path"],
            "entrypoint": sealed_manifest["entrypoint"],
        }
    def failure(category: str, error: str) -> CHarnessResult:
        return CHarnessResult(
            ok=False, mode="compare" if candidate_sources else "discover", call_expr=call_expr,
            parity_passed=False if candidate_sources else None, error=error, bug_category=category,
            capacity_provenance=capacity_prov, exact_capacity_probes=probes,
            exact_capacity_available=all(p["available"] for p in probes) if probes else None,
            compilation_provenance=compilation_info,
        )
    src_list: list[str | Path] = [Path(s).resolve() for s in sources] if sealed_manifest is None else []
    inc_list = list(include_dirs or [])
    hdrs = list(headers or [])
    if not hdrs:
        if sealed_manifest is not None:
            sealed_files = set(sealed_manifest["files"])
            for rel in sealed_manifest["sources"]:
                cand_rel = str(Path(rel).with_suffix(".h"))
                cand_name = Path(rel).with_suffix(".h").name
                if cand_rel in sealed_files and cand_rel not in hdrs:
                    hdrs.append(cand_rel)
                elif (cand_name in sealed_files
                      or any(str(Path(inc) / cand_name) in sealed_files for inc in sealed_manifest["include_dirs"])):
                    if cand_name not in hdrs:
                        hdrs.append(cand_name)
        else:
            # Auto-infer sibling `.h` files matching `.c` stems (e.g. `lz4.c` -> `lz4.h`, `lz4hc.c` -> `lz4hc.h`)
            for sp in src_list:
                cand_h = sp.with_suffix(".h")
                if cand_h.is_file() and cand_h.name not in hdrs:
                    hdrs.append(cand_h.name)
    corpus_str = str(Path(corpus_path).resolve()) if corpus_path else ""

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        if corpus_str:
            original_corpus = corpus_str
            frozen_corpus = td / "corpus.bin"
            limit = 16 * 1024 * 1024
            try:
                with open(original_corpus, "rb") as source, frozen_corpus.open("wb") as frozen:
                    remaining = limit
                    while remaining:
                        chunk = source.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            break
                        frozen.write(chunk)
                        remaining -= len(chunk)
                    truncated = bool(source.read(1)) if remaining == 0 else False
            except OSError as exc:
                return failure("BASELINE_CORPUS_READ_FAILED", str(exc))
            corpus_str = str(frozen_corpus)
            capacity_prov["corpus"] = {"path": original_corpus, "bytes": limit - remaining,
                                       "truncated": truncated, "limit_bytes": limit,
                                       "snapshot_for_verification_and_timing": True}
        base_bin = td / "xray_c_base"
        try:
            ok, err = _compile_harness_binary(
                src_list, inc_list, hdrs, call_expr, verify_call_expr, base_bin,
                extra_cflags, output_capacity, sealed_manifest=sealed_manifest,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return failure("BASELINE_COMPILE_TIMEOUT", "Baseline compilation exceeded its deadline.")
        except (OSError, UnicodeError) as exc:
            return failure("BASELINE_COMPILE_EXEC_FAILED", str(exc))
        if not ok:
            return failure("BASELINE_COMPILE_ERROR", err)

        d_base, category, error = _probe(base_bin, ["verify", corpus_str], timeout_seconds, env=run_env)
        if category:
            return failure("BASELINE_" + category, error + "; check output capacity/API contract")
        expected = [name for name, _ in _edge_corpora()] + (["corpus"] if corpus_str else [])
        if [r["case"] for r in d_base] != expected:
            return failure("BASELINE_EXEC_FAILED", "Verification did not emit every requested case.")
        capacity_prov["case_capacities"] = {
            row["case"]: output_capacity if output_capacity is not None else row["in"] * 2 + 4096
            for row in d_base
        }
        bench_base, category, error = _probe(base_bin, ["verify_bench", corpus_str], timeout_seconds, env=run_env)
        if category or len(bench_base) != 1:
            return failure("BASELINE_BENCHMARK_" + (category or "EXEC_FAILED"), error or "Missing benchmark verification")
        capacity_prov["benchmark_capacity"] = output_capacity if output_capacity is not None else bench_base[0]["in"] * 2 + 4096
        u_base: list[dict[str, Any]] = []
        if check_unaligned:
            expected_u_count = 8 if corpus_str else 7
            u_base, u_cat_b, u_err_b = _probe(base_bin, ["verify_unaligned", corpus_str], timeout_seconds, env=run_env)
            if u_cat_b or len(u_base) != expected_u_count:
                return failure("BASELINE_" + (u_cat_b or "EXEC_FAILED"), u_err_b or "Baseline unaligned slice verification failed")
        if not candidate_sources:
            try:
                rep = discover_hotspots_live(
                    [str(base_bin), "spin", corpus_str, str(max(1, sample_seconds))],
                    sample_seconds=sample_seconds, top_k=10, env=run_env,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return failure("DISCOVERY_TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "DISCOVERY_EXEC_FAILED", str(exc))
            if rep.exec_counters is not None and rep.exec_counters.exit_code != 0:
                result = failure("DISCOVERY_TIMEOUT" if rep.exec_counters.timed_out else "DISCOVERY_EXEC_FAILED",
                                 rep.exec_counters.error or "; ".join(rep.warnings))
                result.hotspot_report = rep
                return result
            return CHarnessResult(ok=True, mode="discover", call_expr=call_expr, hotspot_report=rep,
                                  capacity_provenance=capacity_prov,
                                  compilation_provenance=compilation_info)

        cand_list: list[str | Path] = [Path(s).resolve() for s in candidate_sources] if sealed_manifest is None else []
        cand_bin = td / "xray_c_cand"
        try:
            ok_c, err_c = _compile_harness_binary(
                cand_list, inc_list, hdrs, call_expr, verify_call_expr, cand_bin,
                extra_cflags, output_capacity, sealed_manifest=sealed_manifest,
                sealed_replacements=cand_replacements, timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return failure("CANDIDATE_COMPILE_TIMEOUT", "Candidate compilation exceeded its deadline.")
        except (OSError, UnicodeError) as exc:
            return failure("CANDIDATE_COMPILE_EXEC_FAILED", str(exc))
        if not ok_c:
            return failure("CANDIDATE_COMPILE_ERROR", err_c)
        d_cand, category, error = _probe(cand_bin, ["verify", corpus_str], timeout_seconds, env=run_env)
        if category:
            return failure("CANDIDATE_" + category, error)
        if [r["case"] for r in d_cand] != expected:
            return failure("CANDIDATE_EXEC_FAILED", "Verification did not emit every requested case.")
        byte_exact = d_base == d_cand
        # A caller-supplied roundtrip contract can permit different valid encodings.
        parity_ok = bool(verify_call_expr) or byte_exact

        if not parity_ok:
            for row in d_base + d_cand:
                row.pop("data", None)
            return CHarnessResult(
                ok=True,
                mode="compare",
                call_expr=call_expr,
                parity_passed=False,
                byte_identical=False,
                case_digests_base=d_base,
                case_digests_cand=d_cand,
                error="Output bytes/lengths differed from baseline (supply `--verify-call` if stream format allows non-identical valid encodings).",
                bug_category="VALUE_MISMATCH",
                capacity_provenance=capacity_prov,
                compilation_provenance=compilation_info,
            )

        probes, category, error = _exact_capacity_checks(
            base_bin, cand_bin, d_base, timeout_seconds, corpus_str,
            allow_different_output=bool(verify_call_expr),
            candidate_rows=d_cand, env=run_env,
        )
        if category:
            return failure(category, error)
        if check_unaligned:
            u_cand, u_cat_c, u_err_c = _probe(cand_bin, ["verify_unaligned", corpus_str], timeout_seconds, env=run_env)
            if u_cat_c in ("TIMEOUT", "EXEC_FAILED", "CORPUS_READ_FAILED"):
                return failure("CANDIDATE_" + u_cat_c, u_err_c or "Candidate unaligned slice verification failed")
            if u_cat_c:
                cat_u = u_cat_c if u_cat_c in ("CANARY_OOB_OVERWRITE", "UNWRITTEN_OUTPUT_POISON", "INPUT_MUTATED", "ROUNDTRIP_FAIL") else "UNALIGNED_SLICE_OFFSET_BUG"
                return failure("CANDIDATE_" + cat_u, f"Failed sub-16B unaligned slice-offset canary ({u_cat_c}): {u_err_c}")
            if len(u_cand) != len(u_base):
                return failure("CANDIDATE_EXEC_FAILED", "Candidate did not emit all unaligned slice verification records")
            if not verify_call_expr and u_base != u_cand:
                for row in d_base + d_cand:
                    row.pop("data", None)
                bad_u_cases = [b_r["case"] for b_r, c_r in zip(u_base, u_cand) if b_r != c_r]
                return CHarnessResult(
                    ok=True,
                    mode="compare",
                    call_expr=call_expr,
                    parity_passed=False,
                    byte_identical=False,
                    case_digests_base=d_base,
                    case_digests_cand=d_cand,
                    error=f"Output differed on sub-16B unaligned slice offsets: {bad_u_cases}.",
                    bug_category="UNALIGNED_SLICE_OFFSET_BUG",
                    capacity_provenance=capacity_prov,
                    exact_capacity_available=all(p["available"] for p in probes) if probes else None,
                    exact_capacity_probes=probes,
                    compilation_provenance=compilation_info,
                )
        bench_cand, category, error = _probe(cand_bin, ["verify_bench", corpus_str], timeout_seconds, env=run_env)
        if category or len(bench_cand) != 1:
            return failure("CANDIDATE_BENCHMARK_" + (category or "EXEC_FAILED"), error or "Missing benchmark verification")
        if not verify_call_expr and bench_base != bench_cand:
            return failure("VALUE_MISMATCH", "Outputs differ on the benchmark corpus.")

        expected_stress = [f"seeded_{n}" for n in _stress_lengths("byte_transform", output_capacity)]
        reference = None
        capacity_prov["sanitizers"] = [] if sealed_manifest else ["address", "undefined"]
        for role, binary, inputs, edges, bench in (
            ("BASELINE", base_bin, src_list, d_base, bench_base),
            ("CANDIDATE", cand_bin, cand_list, d_cand, bench_cand),
        ):
            stress, category, error = _probe(binary, ["stress"], timeout_seconds, env=run_env)
            if category or [row["case"] for row in stress] != expected_stress:
                return failure(role + "_" + (category or "EXEC_FAILED"), error or "Incomplete seeded cases")
            if reference is None:
                reference = stress
            elif not verify_call_expr and stress != reference:
                case = next(r["case"] for r, actual in zip(reference, stress) if r != actual)
                return failure("VALUE_MISMATCH", f"Outputs differ on {case}")
            # Sealed comparisons must retain their exact compiler and flags.
            if sealed_manifest is not None:
                continue
            instrumented = td / (binary.name + "_sanitized")
            try:
                built, detail = _compile_harness_binary(
                    inputs, inc_list, hdrs, call_expr, verify_call_expr, instrumented,
                    extra_cflags, output_capacity, sanitize=True, timeout=timeout_seconds,
                )
            except (OSError, UnicodeError, subprocess.TimeoutExpired) as exc:
                return failure(role + "_SANITIZER_BUILD_FAILED", str(exc))
            if not built:
                return failure(role + "_SANITIZER_BUILD_FAILED", detail)
            san_checks: list[tuple[str, list[dict[str, Any]]]] = [("verify", edges), ("stress", stress), ("verify_bench", bench)]
            if check_unaligned:
                san_checks.append(("verify_unaligned", u_base if role == "BASELINE" else u_cand))
            for mode, wanted in san_checks:
                checked, category, error = _probe(instrumented, [mode, corpus_str], timeout_seconds)
                if category or (not verify_call_expr and checked != wanted) or (
                        [r["case"] for r in checked] != [r["case"] for r in wanted]):
                    return failure(role + "_SANITIZER_FAILED", error or f"Instrumented {mode} output differs")
        capacity_prov["seeded_inputs"] = expected_stress

        # Calibrate iteration count so each ABBA child takes ~120–250 ms (far above process-spawn overhead)
        corpus_bytes = next((int(r["in"]) for r in d_base if r.get("case") == "corpus"), 262144)
        reps = max(1, min(2000, int((64 * 1024 * 1024) // max(1024, corpus_bytes))))
        if provenance is not None:
            from .compilation import verify_compilation

            verify_compilation(provenance, timeout=timeout_seconds)
        try:
            abba = run_abba_comparison(
                [str(base_bin), "iters", corpus_str, str(reps)],
                [str(cand_bin), "iters", corpus_str, str(reps)],
                rounds=abba_rounds, fixed_work=True, timeout_s=timeout_seconds,
                control=control, wait_quiet_s=wait_quiet_s, pin_cpu=pin_cpu,
                env=run_env, baseline_label="baseline", candidate_label="candidate",
            )
        except (OSError, subprocess.SubprocessError) as exc:
            result = failure("BENCHMARK_TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "BENCHMARK_EXEC_FAILED", str(exc))
            result.parity_passed = True
            result.byte_identical = byte_exact
            return result
        if not abba.ok:
            result = failure("BENCHMARK_" + abba.verdict, "; ".join(abba.warnings) or abba.verdict)
            result.parity_passed = True
            result.byte_identical = byte_exact
            result.abba_result = abba
            return result
        # Raw bytes are used for equality, not repeated in the digest-only report.
        for row in d_base + d_cand:
            row.pop("data", None)
        # Compute approximate MB/s (decimal 1e6 bytes/s, matching lz4/lz4r convention; includes warmup+reps=reps+1 calls)
        total_mb = (corpus_bytes * (reps + 1)) / 1e6
        base_mbs = round(total_mb / (abba.baseline_median_ms / 1e3), 2) if abba.baseline_median_ms > 0 else None
        cand_mbs = round(total_mb / (abba.candidate_median_ms / 1e3), 2) if abba.candidate_median_ms > 0 else None

        return CHarnessResult(
            ok=True,
            mode="compare",
            call_expr=call_expr,
            parity_passed=True,
            byte_identical=byte_exact,
            case_digests_base=d_base,
            case_digests_cand=d_cand,
            abba_result=abba,
            corpus_throughput_base_mbs=base_mbs,
            corpus_throughput_cand_mbs=cand_mbs,
            capacity_provenance=capacity_prov,
            exact_capacity_available=all(p["available"] for p in probes),
            exact_capacity_probes=probes,
            compilation_provenance=compilation_info,
        )
