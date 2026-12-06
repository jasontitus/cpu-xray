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
from .profiler import ABBAResult, _exec_runner, run_abba_comparison
from .diff_tester import (
    _capacity_provenance, _c_case_declarations, _edge_corpora,
    _exact_capacity_checks, _probe,
)


def _render_c_api_driver(
    headers: list[str],
    call_expr: str,
    verify_call_expr: str | None = None,
    output_capacity: int | None = None,
) -> str:
    inc_lines = "\n".join(
        f'#include <{h[1:-1]}>' if (h.startswith("<") and h.endswith(">")) else f'#include "{h}"'
        for h in headers
    )
    capacity_expr = str(output_capacity) if output_capacity is not None else "IN_LEN * 2 + 4096"
    verify_block = ""
    if verify_call_expr:
        verify_block = f"""
    {{
        uint8_t *verify_backing = (uint8_t *)malloc(IN_LEN + 64);
        if (!verify_backing) {{ free(backing); return 8; }}
        memset(verify_backing, 0x5A, IN_LEN + 64);
        memset(verify_backing, 0xDE, 32);
        memset(verify_backing + 32 + IN_LEN, 0xEF, 32);
        uint8_t *VERIFY_BUF = verify_backing + 32;
        int64_t v_ret = (int64_t)({verify_call_expr});
        for (size_t i = 0; i < 32; i++) {{
            if (verify_backing[i] != 0xDE || verify_backing[32 + IN_LEN + i] != 0xEF ||
                backing[i] != 0xDE || backing[32 + OUT_CAP + i] != 0xEF) {{
                fprintf(stderr, "CANARY_OOB case=%s stage=verify len=%zu\\n", name, IN_LEN);
                free(verify_backing); free(backing); return 4;
            }}
        }}
        if (v_ret < 0 || (size_t)v_ret != IN_LEN || memcmp(VERIFY_BUF, IN, IN_LEN) != 0) {{
            fprintf(stderr, "ROUNDTRIP_FAIL case=%s len=%zu ret=%lld v_ret=%lld\\n", name, IN_LEN, (long long)RET, (long long)v_ret);
            free(verify_backing);
            free(backing);
            return 3;
        }}
        free(verify_backing);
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
{_c_case_declarations()}

static uint64_t monotonic_ns(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}}

static int run_single_case(const char *name, const uint8_t *IN, size_t IN_LEN, FILE *digest_out, size_t OUT_CAP, uint8_t fill) {{
    if (OUT_CAP > SIZE_MAX - 64) return 8;
    size_t guard = 32;
    uint8_t *backing = (uint8_t *)malloc(guard + OUT_CAP + guard);
    if (!backing) return 2;
    memset(backing, fill, guard + OUT_CAP + guard);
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
        fprintf(digest_out, "CASE:%s|in=%zu|ret=%lld|fnv=%016llx|data=", name, IN_LEN, (long long)RET, (unsigned long long)h);
        for (int64_t i = 0; i < RET; i++) fprintf(digest_out, "%02x", OUT[i]);
        fprintf(digest_out, "\\n");
    }}
    free(backing);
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

    if (strcmp(mode, "verify") == 0) {{
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {{
            if (argc > 4 && strcmp(argv[4], cases[i].name)) continue;
            size_t IN_LEN = cases[i].len;
            size_t cap = argc > 3 ? (size_t)strtoull(argv[3], NULL, 10) : {capacity_expr};
            int rc = run_single_case(cases[i].name, cases[i].ptr, IN_LEN, stdout, cap, 0xA5);
            if (rc != 0) return rc;
        }}
        if (corpus_path && corpus_path[0] && (argc <= 4 || !strcmp(argv[4], "corpus"))) {{
            size_t clen = 0;
            uint8_t *cbuf = load_file_or_synth(corpus_path, 16ULL * 1024ULL * 1024ULL, &clen);
            size_t IN_LEN = clen;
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
        int reps = (param >= 1.0) ? (int)param : 1;
        for (int r = 0; r < reps; r++) {{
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
    output_capacity: int | None = None,
) -> tuple[bool, str]:
    src_paths = [Path(s).resolve() for s in sources]
    is_cpp = any(p.suffix in (".cc", ".cpp", ".cxx") for p in src_paths)
    cc = shutil.which("clang++" if is_cpp else "clang") or ("/usr/bin/clang++" if is_cpp else "/usr/bin/clang")

    driver_ext = ".cpp" if is_cpp else ".c"
    driver_path = out_bin.parent / f"{out_bin.name}_driver{driver_ext}"
    driver_path.write_text(_render_c_api_driver(headers, call_expr, verify_call_expr, output_capacity), encoding="utf-8")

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
        c_proc = _exec_runner([cc, *common_flags, "-c", str(tu), "-o", str(obj_p)], 45)
        if c_proc.returncode != 0:
            return False, c_proc.stderr.strip()[-600:]
        obj_paths.append(str(obj_p))

    proc = _exec_runner([cc, *common_flags, *obj_paths, "-o", str(out_bin)], 45)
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
    output_capacity: int | None = None,
    timeout_seconds: float = 30,
) -> CHarnessResult:
    """Compile a zero-boilerplate C/C++ driver for `call_expr` and run live hotspot discovery and/or ABBA diff-verification."""
    provenance = _capacity_provenance(output_capacity)
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    probes: list[dict[str, Any]] = []

    def failure(category: str, error: str) -> CHarnessResult:
        return CHarnessResult(
            ok=False, mode="compare" if candidate_sources else "discover", call_expr=call_expr,
            parity_passed=False if candidate_sources else None, error=error, bug_category=category,
            capacity_provenance=provenance, exact_capacity_probes=probes,
            exact_capacity_available=all(p["available"] for p in probes) if probes else None,
        )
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
            provenance["corpus"] = {"path": original_corpus, "bytes": limit - remaining,
                                    "truncated": truncated, "limit_bytes": limit,
                                    "snapshot_for_verification_and_timing": True}
        base_bin = td / "xray_c_base"
        try:
            ok, err = _compile_harness_binary(src_list, inc_list, hdrs, call_expr, verify_call_expr, base_bin, extra_cflags, output_capacity)
        except subprocess.TimeoutExpired:
            return failure("BASELINE_COMPILE_TIMEOUT", "Baseline compilation exceeded its deadline.")
        except (OSError, UnicodeError) as exc:
            return failure("BASELINE_COMPILE_EXEC_FAILED", str(exc))
        if not ok:
            return failure("BASELINE_COMPILE_ERROR", err)

        d_base, category, error = _probe(base_bin, ["verify", corpus_str], timeout_seconds)
        if category:
            return failure("BASELINE_" + category, error + "; check output capacity/API contract")
        expected = [name for name, _ in _edge_corpora()] + (["corpus"] if corpus_str else [])
        if [r["case"] for r in d_base] != expected:
            return failure("BASELINE_EXEC_FAILED", "Verification did not emit every requested case.")
        provenance["case_capacities"] = {
            row["case"]: output_capacity if output_capacity is not None else row["in"] * 2 + 4096
            for row in d_base
        }
        bench_base, category, error = _probe(base_bin, ["verify_bench", corpus_str], timeout_seconds)
        if category or len(bench_base) != 1:
            return failure("BASELINE_BENCHMARK_" + (category or "EXEC_FAILED"), error or "Missing benchmark verification")
        provenance["benchmark_capacity"] = output_capacity if output_capacity is not None else bench_base[0]["in"] * 2 + 4096

        if not candidate_sources:
            try:
                rep = discover_hotspots_live(
                    [str(base_bin), "spin", corpus_str, str(max(1, sample_seconds))],
                    sample_seconds=sample_seconds, top_k=10,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return failure("DISCOVERY_TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "DISCOVERY_EXEC_FAILED", str(exc))
            if rep.exec_counters is not None and rep.exec_counters.exit_code != 0:
                result = failure("DISCOVERY_TIMEOUT" if rep.exec_counters.timed_out else "DISCOVERY_EXEC_FAILED",
                                 rep.exec_counters.error or "; ".join(rep.warnings))
                result.hotspot_report = rep
                return result
            return CHarnessResult(ok=True, mode="discover", call_expr=call_expr, hotspot_report=rep,
                                  capacity_provenance=provenance)

        cand_list = [Path(s).resolve() for s in candidate_sources]
        cand_bin = td / "xray_c_cand"
        try:
            ok_c, err_c = _compile_harness_binary(cand_list, inc_list, hdrs, call_expr, verify_call_expr, cand_bin, extra_cflags, output_capacity)
        except subprocess.TimeoutExpired:
            return failure("CANDIDATE_COMPILE_TIMEOUT", "Candidate compilation exceeded its deadline.")
        except (OSError, UnicodeError) as exc:
            return failure("CANDIDATE_COMPILE_EXEC_FAILED", str(exc))
        if not ok_c:
            return failure("CANDIDATE_COMPILE_ERROR", err_c)
        d_cand, category, error = _probe(cand_bin, ["verify", corpus_str], timeout_seconds)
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
                capacity_provenance=provenance,
            )

        probes, category, error = _exact_capacity_checks(
            base_bin, cand_bin, d_base, timeout_seconds, corpus_str,
            allow_different_output=bool(verify_call_expr),
            candidate_rows=d_cand,
        )
        if category:
            return failure(category, error)
        bench_cand, category, error = _probe(cand_bin, ["verify_bench", corpus_str], timeout_seconds)
        if category or len(bench_cand) != 1:
            return failure("CANDIDATE_BENCHMARK_" + (category or "EXEC_FAILED"), error or "Missing benchmark verification")
        if not verify_call_expr and bench_base != bench_cand:
            return failure("VALUE_MISMATCH", "Outputs differ on the benchmark corpus.")

        # Calibrate iteration count so each ABBA child takes ~120–250 ms (far above process-spawn overhead)
        corpus_bytes = next((int(r["in"]) for r in d_base if r.get("case") == "corpus"), 262144)
        reps = max(1, min(2000, int((64 * 1024 * 1024) // max(1024, corpus_bytes))))
        try:
            abba = run_abba_comparison(
                [str(base_bin), "iters", corpus_str, str(reps)],
                [str(cand_bin), "iters", corpus_str, str(reps)],
                rounds=abba_rounds, fixed_work=True, timeout_s=timeout_seconds,
                baseline_label="baseline", candidate_label="candidate",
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
            capacity_provenance=provenance,
            exact_capacity_available=all(p["available"] for p in probes),
            exact_capacity_probes=probes,
        )
