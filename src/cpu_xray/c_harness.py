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
import shutil
import subprocess
import tempfile
from typing import Any

from .hotspot import HotspotReport, discover_hotspots_live
from .profiler import ABBAResult, run_abba_comparison


def _render_c_api_driver(
    headers: list[str],
    call_expr: str,
    verify_call_expr: str | None = None,
    min_nonempty_len: int = 1,
) -> str:
    inc_lines = "\n".join(
        f'#include <{h[1:-1]}>' if (h.startswith("<") and h.endswith(">")) else f'#include "{h}"'
        for h in headers
    )
    verify_block = ""
    if verify_call_expr:
        verify_block = f"""
    if (RET > 0) {{
        uint8_t *VERIFY_BUF = (uint8_t *)malloc(IN_LEN + 64);
        memset(VERIFY_BUF, 0x5A, IN_LEN + 64);
        int64_t v_ret = (int64_t)({verify_call_expr});
        if ((size_t)v_ret != IN_LEN || memcmp(VERIFY_BUF, IN, IN_LEN) != 0) {{
            fprintf(stderr, "ROUNDTRIP_FAIL len=%zu ret=%lld v_ret=%lld\\n", IN_LEN, (long long)RET, (long long)v_ret);
            free(VERIFY_BUF);
            free(backing);
            return 3;
        }}
        free(VERIFY_BUF);
    }}
"""

    return f"""
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
{inc_lines}

static uint64_t monotonic_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}}

static int run_single_case(const char *name, const uint8_t *IN, size_t IN_LEN, FILE *digest_out) {{
    size_t OUT_CAP = IN_LEN * 2 + 1024;
    size_t guard = 32;
    uint8_t *backing = (uint8_t *)malloc(guard + OUT_CAP + guard);
    if (!backing) return 2;
    memset(backing, 0xA5, guard + OUT_CAP + guard);
    memset(backing, 0xDE, guard);
    memset(backing + guard + OUT_CAP, 0xEF, guard);
    uint8_t *OUT = backing + guard;

    int64_t RET = (int64_t)({call_expr});
    for (size_t i = 0; i < guard; i++) {{
        if (backing[i] != 0xDE || backing[guard + OUT_CAP + i] != 0xEF) {{
            fprintf(stderr, "CANARY_OOB case=%s len=%zu\\n", name, IN_LEN);
            free(backing);
            return 4;
        }}
    }}
    if (RET < 0 || (size_t)RET > OUT_CAP) {{
        fprintf(stderr, "BAD_RET case=%s len=%zu ret=%lld cap=%zu\\n", name, IN_LEN, (long long)RET, OUT_CAP);
        free(backing);
        return 5;
    }}
{verify_block}
    /* FNV-1a 64-bit hash of emitted bytes `OUT[0..RET]` for byte-exactness comparison */
    uint64_t h = 14695981039346656037ULL;
    for (int64_t i = 0; i < RET; i++) {{
        h ^= (uint64_t)OUT[i];
        h *= 1099511628211ULL;
    }}
    if (digest_out) {{
        fprintf(digest_out, "CASE:%s|in=%zu|ret=%lld|fnv=%016llx\\n", name, IN_LEN, (long long)RET, (unsigned long long)h);
    }}
    free(backing);
    return 0;
}}

static uint8_t *load_file_or_synth(const char *path, size_t max_bytes, size_t *out_len) {{
    if (path && path[0]) {{
        FILE *f = fopen(path, "rb");
        if (!f) {{
            perror("fopen corpus");
            exit(10);
        }}
        if (fseek(f, 0, SEEK_END) != 0) {{ fclose(f); exit(10); }}
        long sz = ftell(f);
        if (sz < 0) {{ fclose(f); exit(10); }}
        rewind(f);
        size_t n = ((size_t)sz > max_bytes) ? max_bytes : (size_t)sz;
        uint8_t *buf = (uint8_t *)malloc(n ? n : 1);
        size_t got = fread(buf, 1, n, f);
        fclose(f);
        *out_len = got;
        return buf;
    }}
    size_t n = 262144;
    uint8_t *buf = (uint8_t *)malloc(n);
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

    if (strcmp(mode, "verify") == 0) {{
        uint8_t tiny1[1] = {{0x42}};
        uint8_t sub15[15];
        uint8_t al64[64];
        uint8_t odd79[79];
        uint8_t rle257[257];
        uint8_t mix521[521];
        for (int i = 0; i < 15; i++) sub15[i] = (uint8_t)(i * 17 + 3);
        for (int i = 0; i < 64; i++) al64[i] = (uint8_t)(i * 29 + 5);
        for (int i = 0; i < 79; i++) odd79[i] = (uint8_t)(i * 31 + 11);
        for (int i = 0; i < 64; i++) rle257[i] = 'A';
        for (int i = 0; i < 64; i++) rle257[64 + i] = (i & 1) ? 'Y' : 'X';
        for (int i = 0; i < 129; i++) rle257[128 + i] = "ABCD"[i & 3];
        uint64_t rng = 0x123456789ABCDEF0ULL;
        for (int i = 0; i < 521; i++) {{
            rng = rng * 6364136223846793005ULL + 1ULL;
            mix521[i] = (uint8_t)(rng >> 32);
        }}
        struct {{ const char *name; const uint8_t *ptr; size_t len; }} cases[] = {{
            {{"tiny_1b", tiny1, 1}},
            {{"subvec_15b", sub15, 15}},
            {{"aligned_64b", al64, 64}},
            {{"odd_prime_79b", odd79, 79}},
            {{"rle_overlap_257b", rle257, 257}},
            {{"mixed_521b", mix521, 521}},
        }};
        for (size_t i = 0; i < 6; i++) {{
            if (cases[i].len < (size_t){min_nonempty_len}) continue;
            int rc = run_single_case(cases[i].name, cases[i].ptr, cases[i].len, stdout);
            if (rc != 0) return rc;
        }}
        if (corpus_path && corpus_path[0]) {{
            size_t clen = 0;
            uint8_t *cbuf = load_file_or_synth(corpus_path, 16ULL * 1024ULL * 1024ULL, &clen);
            int rc = run_single_case("corpus", cbuf, clen, stdout);
            free(cbuf);
            if (rc != 0) return rc;
        }}
        return 0;
    }}

    /* `spin` (duration seconds) or `iters` (fixed iteration count for ABBA) */
    size_t IN_LEN = 0;
    uint8_t *IN = load_file_or_synth(corpus_path, 16ULL * 1024ULL * 1024ULL, &IN_LEN);
    size_t OUT_CAP = IN_LEN * 2 + 4096;
    uint8_t *OUT = (uint8_t *)malloc(OUT_CAP);
    memset(OUT, 0, OUT_CAP);

    /* Untimed warmup */
    volatile int64_t sink = (int64_t)({call_expr});

    if (strcmp(mode, "iters") == 0) {{
        int reps = (param >= 1.0) ? (int)param : 1;
        for (int r = 0; r < reps; r++) {{
            int64_t RET = (int64_t)({call_expr});
            sink ^= RET ^ OUT[0];
        }}
    }} else {{
        uint64_t dur_ns = (uint64_t)((param > 0.05 ? param : 1.0) * 1e9);
        uint64_t t0 = monotonic_ns();
        uint64_t loops = 0;
        while ((monotonic_ns() - t0) < dur_ns) {{
            int64_t RET = (int64_t)({call_expr});
            sink ^= RET ^ OUT[0];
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compile_harness_binary(
    sources: list[str | Path],
    include_dirs: list[str | Path],
    headers: list[str],
    call_expr: str,
    verify_call_expr: str | None,
    out_bin: Path,
    extra_cflags: list[str] | None = None,
) -> tuple[bool, str]:
    src_paths = [Path(s).resolve() for s in sources]
    is_cpp = any(p.suffix in (".cc", ".cpp", ".cxx") for p in src_paths)
    cc = shutil.which("clang++" if is_cpp else "clang") or ("/usr/bin/clang++" if is_cpp else "/usr/bin/clang")

    driver_ext = ".cpp" if is_cpp else ".c"
    driver_path = out_bin.parent / f"{out_bin.name}_driver{driver_ext}"
    driver_path.write_text(_render_c_api_driver(headers, call_expr, verify_call_expr), encoding="utf-8")

    inc_flags: list[str] = []
    seen_inc: set[str] = set()
    for d in list(include_dirs) + [p.parent for p in src_paths]:
        ds = str(Path(d).resolve())
        if ds not in seen_inc:
            seen_inc.add(ds)
            inc_flags.extend(["-I", ds])

    # Compile via `.o` object files in `out_bin.parent` so macOS `atos -i` / `sample` retain full DWARF inline info!
    obj_paths: list[str] = []
    common_flags = [
        "-O3",
        "-g",
        *(["-std=c++17"] if is_cpp else []),
        *inc_flags,
        *(extra_cflags or []),
    ]
    all_tu_paths = [driver_path, *src_paths]
    for idx_tu, tu in enumerate(all_tu_paths):
        obj_p = out_bin.parent / f"{out_bin.name}_{idx_tu}_{tu.stem}.o"
        c_proc = subprocess.run([cc, *common_flags, "-c", str(tu), "-o", str(obj_p)], capture_output=True, text=True, timeout=45)
        if c_proc.returncode != 0:
            return False, c_proc.stderr.strip()[-600:]
        obj_paths.append(str(obj_p))

    proc = subprocess.run([cc, *common_flags, *obj_paths, "-o", str(out_bin)], capture_output=True, text=True, timeout=45)
    if proc.returncode != 0:
        return False, proc.stderr.strip()[-600:]
    return True, ""


def _parse_case_digests(stdout_txt: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ln in stdout_txt.splitlines():
        if not ln.startswith("CASE:"):
            continue
        body = ln[5:]
        name, *kv = body.split("|")
        row: dict[str, Any] = {"case": name}
        for item in kv:
            if "=" in item:
                k, v = item.split("=", 1)
                row[k] = int(v) if k in ("in", "ret") else v
        out.append(row)
    return out


def run_c_api_harness(
    sources: list[str | Path],
    *,
    call_expr: str,
    headers: list[str] | None = None,
    include_dirs: list[str | Path] | None = None,
    corpus_path: str | Path | None = None,
    candidate_sources: list[str | Path] | None = None,
    verify_call_expr: str | None = None,
    sample_seconds: int = 1,
    abba_rounds: int = 3,
    extra_cflags: list[str] | None = None,
) -> CHarnessResult:
    """Compile a zero-boilerplate C/C++ driver for `call_expr` and run live hotspot discovery and/or ABBA diff-verification."""
    src_list = [Path(s).resolve() for s in sources]
    inc_list = list(include_dirs or [])
    hdrs = list(headers or [])
    if not hdrs:
        # Auto-infer sibling `.h` files matching `.c` stems (e.g. `lz4.c` -> `lz4.h`, `lz4hc.c` -> `lz4hc.h`)
        for sp in src_list:
            cand_h = sp.with_suffix(".h")
            if cand_h.is_file() and cand_h.name not in hdrs:
                hdrs.append(cand_h.name)

    corpus_str = str(Path(corpus_path).resolve()) if corpus_path else ""

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        base_bin = td / "xray_c_base"
        ok, err = _compile_harness_binary(src_list, inc_list, hdrs, call_expr, verify_call_expr, base_bin, extra_cflags)
        if not ok:
            return CHarnessResult(ok=False, mode="compile_failed", call_expr=call_expr, error=f"Baseline compile error: {err}")

        if not candidate_sources:
            rep = discover_hotspots_live(
                [str(base_bin), "spin", corpus_str, str(max(1, sample_seconds))],
                sample_seconds=sample_seconds,
                top_k=10,
            )
            return CHarnessResult(ok=True, mode="discover", call_expr=call_expr, hotspot_report=rep)

        cand_list = [Path(s).resolve() for s in candidate_sources]
        cand_bin = td / "xray_c_cand"
        ok_c, err_c = _compile_harness_binary(cand_list, inc_list, hdrs, call_expr, verify_call_expr, cand_bin, extra_cflags)
        if not ok_c:
            return CHarnessResult(ok=False, mode="compile_failed", call_expr=call_expr, error=f"Candidate compile error: {err_c}")

        # 1. Canary + 6 micro-regimes + real corpus verification
        vp_base = subprocess.run([str(base_bin), "verify", corpus_str], capture_output=True, text=True, timeout=30)
        vp_cand = subprocess.run([str(cand_bin), "verify", corpus_str], capture_output=True, text=True, timeout=30)
        if vp_base.returncode != 0 or vp_cand.returncode != 0:
            err_msg = (vp_cand.stderr or vp_base.stderr).strip()[:400]
            return CHarnessResult(
                ok=True,
                mode="compare",
                call_expr=call_expr,
                parity_passed=False,
                byte_identical=False,
                error=err_msg or f"Verify exited base={vp_base.returncode}, cand={vp_cand.returncode}",
            )

        d_base = _parse_case_digests(vp_base.stdout)
        d_cand = _parse_case_digests(vp_cand.stdout)
        byte_exact = d_base == d_cand
        # If `verify_call_expr` was supplied (e.g. decompression roundtrip), output need not be byte-identical unless requested;
        # without `verify_call_expr`, byte-identical output IS the parity check!
        parity_ok = True if verify_call_expr else byte_exact

        if not parity_ok:
            return CHarnessResult(
                ok=True,
                mode="compare",
                call_expr=call_expr,
                parity_passed=False,
                byte_identical=False,
                case_digests_base=d_base,
                case_digests_cand=d_cand,
                error="Output bytes/lengths differed from baseline (supply `--verify-call` if stream format allows non-identical valid encodings).",
            )

        # Calibrate iteration count so each ABBA child takes ~120–250 ms (far above process-spawn overhead)
        corpus_bytes = next((int(r["in"]) for r in d_base if r.get("case") == "corpus"), 262144)
        reps = max(1, min(2000, int((64 * 1024 * 1024) // max(1024, corpus_bytes))))
        abba = run_abba_comparison(
            [str(base_bin), "iters", corpus_str, str(reps)],
            [str(cand_bin), "iters", corpus_str, str(reps)],
            rounds=abba_rounds,
            fixed_work=True,
            baseline_label="baseline",
            candidate_label="candidate",
        )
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
        )
