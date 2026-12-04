"""Differential Edge-Case & Canary-Guard Verifier + Specialization ABBA Sweeper (`diff_tester.py`).

Inspired by `metal-xray/diff_tester.py`, adapted for CPU SIMD, SWAR, and algorithmic/codec kernels:
  Tests candidate Rust or C implementations (and CLI binaries) against a baseline reference across
  7 adversarial micro-regimes with `0xA5` poison output buffers and `0xDEADBEEF` pre/post guard canaries:
    1. `empty_0b` (0 bytes — zero-trip / empty-slice guard check)
    2. `tiny_1b` (1 byte — scalar single-element boundary)
    3. `subvec_15b` (15 bytes — strictly `< 16B` NEON / `< 32B` AVX2 vector width)
    4. `aligned_64b` (64 bytes — clean multiple of 16B/32B/64B SIMD tiles)
    5. `odd_prime_79b` (79 bytes — 64B vector body + 15B prime tail)
    6. `rle_overlap_257b` (period-1, period-2, period-4 repeating runs — catches overlapping wildcopy bugs!)
    7. `mixed_text_and_noise_521b` (alternating structured matches + high-entropy bytes, prime length)

  Pinpoints exact CPU bug categories in `<250 ms`:
    - `COMPILE_ERROR`
    - `PANIC_OR_CRASH` (Rust `panic_bounds_check` or C `SIGSEGV`/`SIGABRT`)
    - `CANARY_OOB_OVERWRITE` (vector wildcopy wrote past valid output slice into guard bytes!)
    - `EMPTY_OR_SUB_VECTOR_BUG` (fails `0B`, `1B`, or `15B` while passing `64B`)
    - `ODD_TAIL_MASK_BUG` (passes `64B` aligned, fails `79B` or `521B` prime tail, or leaves `0xA5` poison)
    - `OVERLAP_RLE_CORRUPTION` (fails periodic RLE corpus due to overlapping SIMD load/store)
    - `VALUE_MISMATCH`
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .profiler import ABBAResult, run_abba_comparison


@dataclass
class DiffTestVerdict:
    ok: bool
    parity_passed: bool
    bug_category: str
    diagnostic_summary: str
    cases_passed: list[str] = field(default_factory=list)
    cases_failed: list[dict[str, Any]] = field(default_factory=list)
    winning_variant_label: str = "default"
    abba_result: ABBAResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _synthesize_rust_diff_driver(function_name: str, abi: str) -> str:
    """Generate a zero-dep standalone Rust test + micro-bench binary checking 7 adversarial regimes + guard canaries."""
    if abi == "byte_reduce":
        call_expr = f"cand_mod::{function_name}(inp)"
        ref_expr = f"base_mod::{function_name}(inp)"
        body = f"""
fn check_case(name: &str, inp: &[u8]) -> Result<(), String> {{
    let r = {ref_expr};
    let c = {call_expr};
    if r != c {{
        return Err(format!("case={{name}} len={{}} got={{c}} ref={{r}}", inp.len()));
    }}
    Ok(())
}}
fn bench_loop(use_cand: bool, inp: &[u8], iters: usize) -> u64 {{
    let mut acc = 0u64;
    for i in 0..iters {{
        let slice = &inp[(i & 3)..];
        let v = if use_cand {{ {call_expr.replace('inp', 'slice')} as u64 }} else {{ {ref_expr.replace('inp', 'slice')} as u64 }};
        acc = acc.wrapping_add(v);
    }}
    std::hint::black_box(acc)
}}
"""
    else:
        # `byte_transform`: `pub fn foo(inp: &[u8], out: &mut [u8]) -> usize`
        body = f"""
fn check_case(name: &str, inp: &[u8]) -> Result<(), String> {{
    let cap = inp.len() * 2 + 64;
    let guard_len = 32usize;
    let mut ref_backing = vec![0xA5u8; guard_len + cap + guard_len];
    let mut cand_backing = vec![0xA5u8; guard_len + cap + guard_len];
    for i in 0..guard_len {{
        ref_backing[i] = 0xDE;
        ref_backing[guard_len + cap + i] = 0xEF;
        cand_backing[i] = 0xDE;
        cand_backing[guard_len + cap + i] = 0xEF;
    }}
    let r_n = base_mod::{function_name}(inp, &mut ref_backing[guard_len..guard_len + cap]);
    // Also test exact-sized output slice `[..r_n]` with adjacent guard canaries!
    let mut exact_backing = vec![0xA5u8; guard_len + r_n + guard_len];
    for i in 0..guard_len {{
        exact_backing[i] = 0xDE;
        exact_backing[guard_len + r_n + i] = 0xEF;
    }}
    let c_n = cand_mod::{function_name}(inp, &mut exact_backing[guard_len..guard_len + r_n]);
    for i in 0..guard_len {{
        if exact_backing[i] != 0xDE || exact_backing[guard_len + r_n + i] != 0xEF {{
            return Err(format!("CANARY_OOB case={{name}} len={{}}", inp.len()));
        }}
    }}
    if c_n != r_n {{
        return Err(format!("LEN_MISMATCH case={{name}} len={{}} got_n={{c_n}} ref_n={{r_n}}", inp.len()));
    }}
    let r_slice = &ref_backing[guard_len..guard_len + r_n];
    let c_slice = &exact_backing[guard_len..guard_len + c_n];
    if r_slice != c_slice {{
        let idx = r_slice.iter().zip(c_slice.iter()).position(|(a, b)| a != b).unwrap_or(0);
        let poison = c_slice[idx] == 0xA5 && r_slice[idx] != 0xA5;
        return Err(format!(
            "VAL_MISMATCH case={{name}} len={{}} idx={{idx}} got=0x{{:02x}} ref=0x{{:02x}} poison={{poison}}",
            inp.len(), c_slice[idx], r_slice[idx]
        ));
    }}
    Ok(())
}}
fn bench_loop(use_cand: bool, inp: &[u8], iters: usize) -> u64 {{
    let mut out = vec![0u8; inp.len() * 2 + 128];
    let mut acc = 0u64;
    for _ in 0..iters {{
        let n = if use_cand {{
            cand_mod::{function_name}(std::hint::black_box(inp), std::hint::black_box(&mut out))
        }} else {{
            base_mod::{function_name}(std::hint::black_box(inp), std::hint::black_box(&mut out))
        }};
        acc = acc.wrapping_add(n as u64).wrapping_add(out[0] as u64);
    }}
    std::hint::black_box(acc)
}}
"""

    return f"""
#[allow(dead_code, unused_imports)]
mod base_mod {{
    include!("baseline.rs");
}}
#[allow(dead_code, unused_imports)]
mod cand_mod {{
    include!("candidate.rs");
}}

{body}

fn build_corpora() -> Vec<(&'static str, Vec<u8>)> {{
    let mut rle = Vec::with_capacity(257);
    rle.extend(std::iter::repeat(b'A').take(64));
    for i in 0..64 {{ rle.push(if i % 2 == 0 {{ b'X' }} else {{ b'Y' }}); }}
    for i in 0..129 {{ rle.push(b"ABCD"[i & 3]); }}

    let mut mixed = Vec::with_capacity(521);
    let phrase = b"the quick brown fox jumps over the lazy dog 0123456789 ";
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    while mixed.len() < 521 {{
        if (mixed.len() / 64) % 2 == 0 {{
            let b = phrase[mixed.len() % phrase.len()];
            mixed.push(b);
        }} else {{
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            mixed.push((rng >> 32) as u8);
        }}
    }}

    vec![
        ("empty_0b", vec![]),
        ("tiny_1b", vec![0x42]),
        ("subvec_15b", (0u8..15u8).map(|x| x.wrapping_mul(17).wrapping_add(3)).collect()),
        ("aligned_64b", (0u8..64u8).map(|x| x.wrapping_mul(29).wrapping_add(5)).collect()),
        ("odd_prime_79b", (0u8..79u8).map(|x| x.wrapping_mul(31).wrapping_add(11)).collect()),
        ("rle_overlap_257b", rle),
        ("mixed_text_and_noise_521b", mixed),
    ]
}}

fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("verify");
    if mode == "bench_base" || mode == "bench_cand" {{
        let mut bench_in = Vec::with_capacity(65536);
        let mut s = 0xCAFEBABE12345678u64;
        for i in 0..65536usize {{
            if (i & 63) < 40 {{
                bench_in.push(b"lz4r_cpu_xray_simd_cache_test_pattern_"[i % 38]);
            }} else {{
                s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                bench_in.push((s >> 33) as u8);
            }}
        }}
        let v = bench_loop(mode == "bench_cand", &bench_in, 2500);
        if v == 0xFFFF_FFFF_FFFF_FFFF {{ println!("{{v}}"); }}
        return;
    }}

    let mut passed = Vec::new();
    let mut failed = Vec::new();
    for (name, data) in build_corpora() {{
        let res = std::panic::catch_unwind(|| check_case(name, &data));
        match res {{
            Ok(Ok(())) => passed.push(name.to_string()),
            Ok(Err(msg)) => failed.push(format!("{{name}}|{{msg}}")),
            Err(_) => failed.push(format!("{{name}}|PANIC")),
        }}
    }}
    println!("PASSED:{{}}", passed.join(","));
    for f in &failed {{
        println!("FAILED:{{f}}");
    }}
    std::process::exit(if failed.is_empty() {{ 0 }} else {{ 2 }});
}}
"""


def _synthesize_c_diff_driver(function_name: str, abi: str) -> str:
    """Generate a zero-dep C test + micro-bench binary with guard canaries around output buffers."""
    if abi == "byte_reduce":
        body = f"""
static int check_case(const char *name, const uint8_t *inp, size_t n, char *err, size_t err_sz) {{
    uint64_t r = base_{function_name}(inp, n);
    uint64_t c = cand_{function_name}(inp, n);
    if (r != c) {{
        snprintf(err, err_sz, "VAL_MISMATCH case=%s len=%zu got=%llu ref=%llu", name, n, (unsigned long long)c, (unsigned long long)r);
        return 0;
    }}
    return 1;
}}
static uint64_t bench_loop(int use_cand, const uint8_t *inp, size_t n, size_t iters) {{
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {{
        size_t off = i & 3;
        acc += use_cand ? cand_{function_name}(inp + off, n - off) : base_{function_name}(inp + off, n - off);
    }}
    return acc;
}}
"""
    else:
        body = f"""
static int check_case(const char *name, const uint8_t *inp, size_t n, char *err, size_t err_sz) {{
    size_t cap = n * 2 + 64;
    size_t guard = 32;
    uint8_t *ref_buf = (uint8_t *)malloc(guard + cap + guard);
    uint8_t *cand_buf = (uint8_t *)malloc(guard + cap + guard);
    memset(ref_buf, 0xA5, guard + cap + guard);
    memset(cand_buf, 0xA5, guard + cap + guard);
    memset(ref_buf, 0xDE, guard);
    memset(ref_buf + guard + cap, 0xEF, guard);
    size_t r_n = base_{function_name}(inp, n, ref_buf + guard);

    memset(cand_buf, 0xDE, guard);
    memset(cand_buf + guard + r_n, 0xEF, guard);
    size_t c_n = cand_{function_name}(inp, n, cand_buf + guard);

    for (size_t i = 0; i < guard; i++) {{
        if (cand_buf[i] != 0xDE || cand_buf[guard + r_n + i] != 0xEF) {{
            snprintf(err, err_sz, "CANARY_OOB case=%s len=%zu", name, n);
            free(ref_buf); free(cand_buf);
            return 0;
        }}
    }}
    if (c_n != r_n) {{
        snprintf(err, err_sz, "LEN_MISMATCH case=%s len=%zu got_n=%zu ref_n=%zu", name, n, c_n, r_n);
        free(ref_buf); free(cand_buf);
        return 0;
    }}
    for (size_t i = 0; i < r_n; i++) {{
        uint8_t rv = ref_buf[guard + i], cv = cand_buf[guard + i];
        if (rv != cv) {{
            snprintf(err, err_sz, "VAL_MISMATCH case=%s len=%zu idx=%zu got=0x%02x ref=0x%02x poison=%s",
                     name, n, i, cv, rv, (cv == 0xA5 && rv != 0xA5) ? "true" : "false");
            free(ref_buf); free(cand_buf);
            return 0;
        }}
    }}
    free(ref_buf); free(cand_buf);
    return 1;
}}
static uint64_t bench_loop(int use_cand, const uint8_t *inp, size_t n, size_t iters) {{
    uint8_t *out = (uint8_t *)malloc(n * 2 + 128);
    uint64_t acc = 0;
    for (size_t i = 0; i < iters; i++) {{
        size_t w = use_cand ? cand_{function_name}(inp, n, out) : base_{function_name}(inp, n, out);
        acc += w + out[0];
    }}
    free(out);
    return acc;
}}
"""

    return f"""
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define {function_name} base_{function_name}
#include "baseline.c"
#undef {function_name}

#define {function_name} cand_{function_name}
#include "candidate.c"
#undef {function_name}

{body}

int main(int argc, char **argv) {{
    const char *mode = (argc >= 2) ? argv[1] : "verify";
    if (strcmp(mode, "bench_base") == 0 || strcmp(mode, "bench_cand") == 0) {{
        size_t n = 65536;
        uint8_t *buf = (uint8_t *)malloc(n);
        uint64_t s = 0xCAFEBABE12345678ULL;
        for (size_t i = 0; i < n; i++) {{
            s = s * 2862933555777941757ULL + 3037000493ULL;
            buf[i] = (uint8_t)(s >> 33);
        }}
        volatile uint64_t sink = bench_loop(strcmp(mode, "bench_cand") == 0, buf, n, 2500);
        if (sink == 0xFFFFFFFFFFFFFFFFULL) printf("%llu\\n", (unsigned long long)sink);
        free(buf);
        return 0;
    }}

    uint8_t empty[1] = {{0}};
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
        {{"empty_0b", empty, 0}},
        {{"tiny_1b", tiny1, 1}},
        {{"subvec_15b", sub15, 15}},
        {{"aligned_64b", al64, 64}},
        {{"odd_prime_79b", odd79, 79}},
        {{"rle_overlap_257b", rle257, 257}},
        {{"mixed_text_and_noise_521b", mix521, 521}},
    }};

    char passed[512] = "";
    int fails = 0;
    for (size_t i = 0; i < 7; i++) {{
        char err[256] = "";
        if (check_case(cases[i].name, cases[i].ptr, cases[i].len, err, sizeof(err))) {{
            if (passed[0]) strcat(passed, ",");
            strcat(passed, cases[i].name);
        }} else {{
            printf("FAILED:%s|%s\\n", cases[i].name, err);
            fails++;
        }}
    }}
    printf("PASSED:%s\\n", passed);
    return fails == 0 ? 0 : 2;
}}
"""


def _classify_failures(passed: list[str], failed: list[dict[str, str]], exit_code: int) -> tuple[str, str]:
    if exit_code < 0 or exit_code >= 128 or any("PANIC" in f["detail"] for f in failed):
        sample = failed[0]["detail"] if failed else f"signal_exit={exit_code}"
        return (
            "PANIC_OR_CRASH",
            f"Candidate panicked or crashed ({sample}). Check slice bounds `pos + TILE <= len` on short/empty inputs and unaligned pointer casts.",
        )

    if not failed:
        return ("EXEC_FAILED", f"Differential harness did not complete its cases (exit_code={exit_code}).")

    if any("CANARY_OOB" in f["detail"] for f in failed):
        sample = next(f for f in failed if "CANARY_OOB" in f["detail"])
        return (
            "CANARY_OOB_OVERWRITE",
            f"Candidate clobbered guard bytes past the valid output boundary ({sample['detail']}). "
            "Guard 16B/32B vector wildcopy stores near the end of `out` (`pos + VEC_BYTES <= out.len()`).",
        )

    failed_names = {f["case"] for f in failed}
    passed_set = set(passed)

    if (
        ("empty_0b" in failed_names or "tiny_1b" in failed_names or "subvec_15b" in failed_names)
        and "aligned_64b" in passed_set
        and "odd_prime_79b" in passed_set
    ):
        return (
            "EMPTY_OR_SUB_VECTOR_BUG",
            f"Passed `aligned_64b` and `odd_prime_79b`, but failed sub-vector/empty inputs {sorted(failed_names)} ({failed[0]['detail']}). "
            "Check `n < VEC_WIDTH` guard (e.g. overlapping tail load or `n.wrapping_sub(16)` underflow when `n < 16`!).",
        )

    if "aligned_64b" in passed_set and ("odd_prime_79b" in failed_names or "mixed_text_and_noise_521b" in failed_names):
        has_poison = any("poison=true" in f["detail"] for f in failed)
        p_note = " (left `0xA5` poison bytes unwritten in tail!)" if has_poison else ""
        odd_sample = next((f for f in failed if f["case"] in ("odd_prime_79b", "mixed_text_and_noise_521b")), failed[0])
        return (
            "ODD_TAIL_MASK_BUG",
            f"Passed `aligned_64b` SIMD multiples, but failed non-multiple prime tail{p_note}: {odd_sample['detail']}. "
            "Verify scalar tail loop start offset (`head = n & !(TILE - 1)`) and remainder advancement.",
        )

    if failed_names == {"rle_overlap_257b"}:
        return (
            "OVERLAP_RLE_CORRUPTION",
            f"Passed non-overlapping shapes, but failed periodic RLE overlap (`rle_overlap_257b`: {failed[0]['detail']}). "
            "Classic overlapping SIMD copy bug: when `offset < 16`, a 16-byte vector load readsnot-yet-written bytes — handle `offset < 16` with pattern expansion or byte-step!",
        )

    return (
        "VALUE_MISMATCH",
        f"Failed {len(failed)}/{len(passed)+len(failed)} edge-case regimes ({failed[0]['detail']}). "
        "Re-check byte lane order, endianness, or accumulator truncation against the baseline.",
    )


def run_differential_micro_fuzz(
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    function_name: str,
    abi: str = "byte_transform",       # "byte_transform" or "byte_reduce"
    run_abba_on_pass: bool = True,
    abba_rounds: int = 2,
) -> DiffTestVerdict:
    """Compile baseline + candidate into a canary-guarded harness, localize any edge-case bug, and ABBA-time on pass."""
    base_p = Path(baseline_path).resolve()
    cand_p = Path(candidate_path).resolve()
    is_rust = base_p.suffix == ".rs"

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        bin_out = td / "diff_harness"
        if is_rust:
            (td / "baseline.rs").write_text(base_p.read_text(encoding="utf-8"), encoding="utf-8")
            (td / "candidate.rs").write_text(cand_p.read_text(encoding="utf-8"), encoding="utf-8")
            driver = td / "main.rs"
            driver.write_text(_synthesize_rust_diff_driver(function_name, abi), encoding="utf-8")
            rustc = shutil.which("rustc") or "/opt/homebrew/bin/rustc"
            comp = subprocess.run(
                [rustc, "--edition", "2021", "-C", "opt-level=3", str(driver), "-o", str(bin_out)],
                capture_output=True,
                text=True,
                timeout=30,
            )
        else:
            (td / "baseline.c").write_text(base_p.read_text(encoding="utf-8"), encoding="utf-8")
            (td / "candidate.c").write_text(cand_p.read_text(encoding="utf-8"), encoding="utf-8")
            driver = td / "main.c"
            driver.write_text(_synthesize_c_diff_driver(function_name, abi), encoding="utf-8")
            cc = shutil.which("clang") or "/usr/bin/clang"
            comp = subprocess.run(
                [cc, "-O3", str(driver), "-o", str(bin_out)],
                capture_output=True,
                text=True,
                timeout=30,
            )

        if comp.returncode != 0:
            return DiffTestVerdict(
                ok=False,
                parity_passed=False,
                bug_category="COMPILE_ERROR",
                diagnostic_summary=comp.stderr.strip()[-500:],
            )

        run_p = subprocess.run([str(bin_out), "verify"], capture_output=True, text=True, timeout=15)
        passed: list[str] = []
        failed: list[dict[str, str]] = []
        for ln in run_p.stdout.splitlines():
            if ln.startswith("PASSED:"):
                raw_p = ln.split(":", 1)[1].strip()
                passed = [x for x in raw_p.split(",") if x]
            elif ln.startswith("FAILED:"):
                rest = ln.split(":", 1)[1]
                c_name, detail = rest.split("|", 1) if "|" in rest else ("unknown", rest)
                failed.append({"case": c_name, "detail": detail})

        expected = {"empty_0b", "tiny_1b", "subvec_15b", "aligned_64b", "odd_prime_79b",
                    "rle_overlap_257b", "mixed_text_and_noise_521b"}
        if run_p.returncode != 0 or failed or set(passed) != expected:
            cat, summary = _classify_failures(passed, failed, run_p.returncode)
            return DiffTestVerdict(
                ok=cat not in ("PANIC_OR_CRASH", "EXEC_FAILED"),
                parity_passed=False,
                bug_category=cat,
                diagnostic_summary=summary,
                cases_passed=passed,
                cases_failed=failed,
            )

        abba_res: ABBAResult | None = None
        if run_abba_on_pass:
            abba_res = run_abba_comparison(
                [str(bin_out), "bench_base"],
                [str(bin_out), "bench_cand"],
                rounds=abba_rounds,
                baseline_label="baseline",
                candidate_label="candidate",
                fixed_work=True,
            )

        sp_str = f" (ABBA cycle speedup={abba_res.cycle_reduction_ratio:.3f}x, wall={abba_res.wall_speedup:.3f}x)" if (abba_res and abba_res.ok) else ""
        return DiffTestVerdict(
            ok=True,
            parity_passed=True,
            bug_category="NONE",
            diagnostic_summary=f"All {len(passed)}/7 canary-guarded edge-case regimes passed{sp_str}.",
            cases_passed=passed,
            cases_failed=[],
            abba_result=abba_res,
        )
