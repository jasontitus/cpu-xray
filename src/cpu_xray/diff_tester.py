"""Differential byte-kernel verification with isolated reference and candidate probes.

Canaries observe writes at the supplied capacity; they are not a memory-safety proof.
Exact-returned-length probes run only after the reference honors that capacity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .profiler import ABBAResult, _exec_runner, run_abba_comparison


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
    capacity_provenance: dict[str, Any] = field(default_factory=dict)
    exact_capacity_available: bool | None = None
    exact_capacity_probes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _capacity_provenance(capacity: int | None) -> dict[str, Any]:
    if capacity is not None and (isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0):
        raise ValueError("output_capacity must be a nonnegative integer")
    return {
        "source": "explicit" if capacity is not None else "heuristic",
        "bytes": capacity,
        "formula": None if capacity is not None else "input_length * 2 + 4096",
        "guaranteed_api_bound": False,
        "warning": "Caller must supply an API-appropriate capacity; guards are observations, not a memory-safety proof.",
    }


def _edge_corpora() -> list[tuple[str, bytes]]:
    phrase = b"the quick brown fox jumps over the lazy dog 0123456789 "
    mixed = bytearray()
    rng = 0x123456789ABCDEF0
    for i in range(521):
        if (i // 64) % 2 == 0:
            mixed.append(phrase[i % len(phrase)])
        else:
            rng = (rng * 6364136223846793005 + 1) & ((1 << 64) - 1)
            mixed.append((rng >> 32) & 255)
    return [
        ("empty_0b", b""),
        ("tiny_1b", b"\x42"),
        ("subvec_15b", bytes((i * 17 + 3) & 255 for i in range(15))),
        ("aligned_64b", bytes((i * 29 + 5) & 255 for i in range(64))),
        ("odd_prime_79b", bytes((i * 31 + 11) & 255 for i in range(79))),
        ("rle_overlap_257b", b"A" * 64 + b"XY" * 32 + (b"ABCD" * 33)[:129]),
        ("mixed_text_and_noise_521b", bytes(mixed)),
    ]


def _c_case_declarations() -> str:
    declarations = []
    entries = []
    for i, (name, data) in enumerate(_edge_corpora()):
        declarations.append(f"static const uint8_t case_{i}[] = {{{','.join(map(str, data)) or '0'}}};")
        entries.append(f'{{"{name}", case_{i}, {len(data)}}}')
    return "\n".join(declarations) + "\nstatic const struct { const char *name; const uint8_t *ptr; size_t len; } cases[] = {\n" + ",\n".join(entries) + "\n};"


def _stress_lengths(abi: str, capacity: int | None) -> tuple[int, ...]:
    # An explicit transform capacity may only cover the original small inputs.
    sizes = (1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 511)
    return sizes if capacity is not None and abi == "byte_transform" else sizes + (4097, 4099, 131071)


_SANITIZER_FLAGS = ("-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer")


def _c_stress_mode(abi: str, output_capacity: int | None, probe_call: str) -> str:
    """Exercise varied alignment with the input ending at the allocation boundary."""
    return f"""
    if (!strcmp(mode, "stress")) {{
        const size_t lengths[] = {{{','.join(map(str, _stress_lengths(abi, output_capacity)))}}};
        uint32_t seed = 0xbadc0de;
        for (size_t i = 0; i < sizeof(lengths) / sizeof(*lengths); ++i) {{
            size_t n = lengths[i], offset = i % 4;
            uint8_t *raw = (uint8_t *)malloc(n + offset);
            if (!raw) return 8;
            uint8_t *inp = raw + offset;
            for (size_t j = 0; j < n; ++j) {{
                seed = seed * 1664525u + 1013904223u;
                inp[j] = (uint8_t)(seed >> 24);
            }}
            char name[32];
            snprintf(name, sizeof(name), "seeded_%zu", n);
            int rc = {probe_call};
            free(raw);
            if (rc) return rc;
        }}
        return 0;
    }}
"""


def _synthesize_c_diff_driver(function_name: str, abi: str, output_capacity: int | None = None) -> str:
    cap = str(output_capacity) if output_capacity is not None else "n * 2 + 4096"
    if abi == "byte_reduce":
        call = f"uint64_t value = {function_name}(inp, n); size_t ret = 0;"
        bench = f"sink += {function_name}(inp + (i & 3), n - (i & 3));"
    else:
        call = f"size_t ret = {function_name}(inp, n, out); uint64_t value = 0;"
        bench = f"sink += {function_name}(inp, n, out);"
    benchmark_cases = 4 if abi == "byte_reduce" else 1
    return f"""
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "implementation.c"
{_c_case_declarations()}
static int probe_ex(const char *name, const uint8_t *raw_inp, size_t n, size_t cap, uint8_t fill,
                    size_t in_off, size_t out_off, int emit, uint8_t **saved_out, size_t *saved_ret, uint64_t *saved_val) {{
    if (in_off > 15 || out_off > 15 || cap > SIZE_MAX - 128 || n > SIZE_MAX - 128) return 8;
    size_t in_pre = 32u + in_off;
    uint8_t *in_backing = (uint8_t *)malloc(in_pre + n);
    uint8_t *buf = (uint8_t *)malloc(cap + 96);
    if (!in_backing || !buf) {{ free(in_backing); free(buf); return 8; }}
    int exact_in_end = 1;
    if ((((uintptr_t)in_backing + in_pre) & 15u) != in_off) {{
        free(in_backing);
        in_backing = (uint8_t *)malloc(n + 96);
        if (!in_backing) {{ free(buf); return 8; }}
        size_t in_pad = (16u - (size_t)(((uintptr_t)in_backing + 32u) & 15u)) & 15u;
        in_pre = 32u + in_pad + in_off;
        exact_in_end = 0;
    }}
    memset(in_backing, 0xDE, in_pre);
    if (n) memcpy(in_backing + in_pre, raw_inp, n);
    if (!exact_in_end) memset(in_backing + in_pre + n, 0xEF, 32);
    const uint8_t *inp = in_backing + in_pre;

    size_t out_pad = (16u - (size_t)(((uintptr_t)buf + 32u) & 15u)) & 15u;
    size_t out_pre = 32u + out_pad + out_off;
    memset(buf, fill, out_pre + cap + 32u);
    memset(buf, 0xDE, out_pre);
    memset(buf + out_pre + cap, 0xEF, 32);
    uint8_t *out = buf + out_pre;
    {call}
    for (size_t i = 0; i < in_pre; i++) {{
        if (in_backing[i] != 0xDE) {{
            fprintf(stderr, "CANARY_OOB case=%s stage=input_pre cap=%zu\\n", name, cap);
            free(in_backing); free(buf); return 4;
        }}
    }}
    if (!exact_in_end) {{
        for (size_t i = 0; i < 32; i++) {{
            if (in_backing[in_pre + n + i] != 0xEF) {{
                fprintf(stderr, "CANARY_OOB case=%s stage=input_post cap=%zu\\n", name, cap);
                free(in_backing); free(buf); return 4;
            }}
        }}
    }}
    if (n && memcmp(inp, raw_inp, n) != 0) {{
        fprintf(stderr, "INPUT_MUTATED case=%s len=%zu\\n", name, n);
        free(in_backing); free(buf); return 7;
    }}
    for (size_t i = 0; i < out_pre; i++) {{
        if (buf[i] != 0xDE) {{
            fprintf(stderr, "CANARY_OOB case=%s cap=%zu\\n", name, cap);
            free(in_backing); free(buf); return 4;
        }}
    }}
    for (size_t i = 0; i < 32; i++) {{
        if (buf[out_pre + cap + i] != 0xEF) {{
            fprintf(stderr, "CANARY_OOB case=%s cap=%zu\\n", name, cap);
            free(in_backing); free(buf); return 4;
        }}
    }}
    if (ret > cap) {{
        fprintf(stderr, "BAD_RET case=%s len=%zu ret=%zu cap=%zu\\n", name, n, ret, cap);
        free(in_backing); free(buf); return 5;
    }}
    if (saved_ret) *saved_ret = ret;
    if (saved_val) *saved_val = value;
    if (saved_out) {{
        *saved_out = (uint8_t *)malloc(ret ? ret : 1);
        if (!*saved_out) {{ free(in_backing); free(buf); return 8; }}
        if (ret) memcpy(*saved_out, out, ret);
    }}
    if (emit) {{
        printf("CASE:%s|in=%zu|ret=%zu|value=%llu|data=", name, n, ret, (unsigned long long)value);
        for (size_t i = 0; i < ret; i++) printf("%02x", out[i]);
        printf("\\n");
    }}
    free(in_backing); free(buf); return 0;
}}
static int probe(const char *name, const uint8_t *inp, size_t n, size_t cap, uint8_t fill) {{
    return probe_ex(name, inp, n, cap, fill, 0, 0, 1, NULL, NULL, NULL);
}}
static int probe_unaligned_pair(const char *base_name, const uint8_t *inp, size_t n, size_t cap, size_t in_off, size_t out_off) {{
    char tag[96];
    snprintf(tag, sizeof(tag), "%s_unaligned_in%zu_out%zu", base_name, in_off, out_off);
    uint8_t *out_a = NULL, *out_b = NULL;
    size_t ret_a = 0, ret_b = 0;
    uint64_t val_a = 0, val_b = 0;
    int rc = probe_ex(tag, inp, n, cap, 0xA5, in_off, out_off, 0, &out_a, &ret_a, &val_a);
    if (rc) {{ free(out_a); return rc; }}
    rc = probe_ex(tag, inp, n, cap, 0x5A, in_off, out_off, 0, &out_b, &ret_b, &val_b);
    if (rc) {{ free(out_a); free(out_b); return rc; }}
    if (ret_a != ret_b || val_a != val_b || (ret_a && memcmp(out_a, out_b, ret_a) != 0)) {{
        fprintf(stderr, "UNWRITTEN_POISON case=%s len=%zu ret_a=%zu ret_b=%zu\\n", tag, n, ret_a, ret_b);
        free(out_a); free(out_b); return 6;
    }}
    printf("CASE:%s|in=%zu|ret=%zu|value=%llu|data=", tag, n, ret_a, (unsigned long long)val_a);
    for (size_t i = 0; i < ret_a; i++) printf("%02x", out_a[i]);
    printf("\\n");
    free(out_a); free(out_b);
    return 0;
}}
int main(int argc, char **argv) {{
    const char *mode = argc > 1 ? argv[1] : "verify";
    if (!strcmp(mode, "verify_unaligned")) {{
        static const struct {{ size_t case_idx; size_t in_off; size_t out_off; }} specs[] = {{
            {{2, 1, 3}}, {{3, 1, 1}}, {{3, 0, 4}}, {{3, 3, 5}}, {{4, 8, 0}}, {{4, 1, 3}}, {{6, 7, 1}}
        }};
        for (size_t si = 0; si < sizeof(specs) / sizeof(specs[0]); si++) {{
            size_t ci = specs[si].case_idx;
            size_t n = cases[ci].len;
            size_t cap = {cap};
            int rc = probe_unaligned_pair(cases[ci].name, cases[ci].ptr, n, cap, specs[si].in_off, specs[si].out_off);
            if (rc) return rc;
        }}
        return 0;
    }}
{_c_stress_mode(abi, output_capacity, f"probe_ex(name, inp, n, {cap}, (uint8_t)seed, offset, 0, 1, NULL, NULL, NULL)")}
    if (!strcmp(mode, "bench") || !strcmp(mode, "verify_bench")) {{
        size_t n = 65536;
        uint8_t *inp = (uint8_t *)malloc(n);
        if (!inp) return 8;
        for (size_t i = 0; i < n; i++) inp[i] = case_6[i % sizeof(case_6)];
        size_t cap = {cap};
        if (!strcmp(mode, "verify_bench")) {{
            for (size_t off = 0; off < {benchmark_cases}; off++) {{
                char name[32];
                if (off) snprintf(name, sizeof(name), "benchmark_offset_%zu", off);
                else strcpy(name, "benchmark");
                int rc = probe(name, inp + off, n - off, cap, 0);
                if (rc) {{ free(inp); return rc; }}
            }}
            free(inp); return 0;
        }}
        uint8_t *out = (uint8_t *)calloc(cap ? cap : 1, 1);
        if (!out) {{ free(inp); return 8; }}
        volatile uint64_t sink = 0;
        for (size_t i = 0; i < 2500; i++) {{
            __asm__ __volatile__("" : : "r"(inp), "r"(out) : "memory");
            {bench}
            __asm__ __volatile__("" : : "r"(out) : "memory");
        }}
        if (sink == UINT64_MAX) printf("%llu\\n", (unsigned long long)sink);
        free(out); free(inp); return 0;
    }}
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {{
        if (argc > 2 && strcmp(argv[2], cases[i].name)) continue;
        size_t n = cases[i].len;
        size_t cap = argc > 3 ? (size_t)strtoull(argv[3], NULL, 10) : {cap};
        int rc = probe(cases[i].name, cases[i].ptr, n, cap, 0xA5);
        if (rc) return rc;
    }}
    return 0;
}}
"""


def _synthesize_rust_diff_driver(function_name: str, abi: str, output_capacity: int | None = None) -> str:
    cap = str(output_capacity) if output_capacity is not None else "n * 2 + 4096"
    cases = ",\n".join(f'("{name}", &[{",".join(map(str, data))}])' for name, data in _edge_corpora())
    if abi == "byte_reduce":
        call = f"let value = implementation::{function_name}(inp_slice) as u64; let ret = 0usize;"
        bench = f"sink = sink.wrapping_add(implementation::{function_name}(std::hint::black_box(&inp[(i & 3)..])) as u64);"
    else:
        call = f"let ret = implementation::{function_name}(inp_slice, &mut buf[out_pre..out_pre + cap]); let value = 0u64;"
        bench = f"sink = sink.wrapping_add(implementation::{function_name}(std::hint::black_box(&inp), std::hint::black_box(&mut out)) as u64);"
    benchmark_cases = 4 if abi == "byte_reduce" else 1
    return f"""
mod implementation {{ include!("implementation.rs"); }}
static CASES: &[(&str, &[u8])] = &[{cases}];
fn probe_ex(name: &str, raw_inp: &[u8], cap: usize, fill: u8, in_off: usize, out_off: usize, emit: bool) -> Result<(usize, u64, Vec<u8>), String> {{
    let mut in_buf = vec![0xDEu8; raw_inp.len().checked_add(96).ok_or("CAPACITY_OVERFLOW")?];
    let in_pad = (16usize.wrapping_sub((in_buf.as_ptr() as usize).wrapping_add(32) & 15)) & 15;
    let in_pre = 32 + in_pad + (in_off & 15);
    in_buf[..in_pre].fill(0xDE);
    in_buf[in_pre..in_pre + raw_inp.len()].copy_from_slice(raw_inp);
    in_buf[in_pre + raw_inp.len()..in_pre + raw_inp.len() + 32].fill(0xEF);
    let inp_slice = &in_buf[in_pre..in_pre + raw_inp.len()];

    let mut buf = vec![fill; cap.checked_add(96).ok_or("CAPACITY_OVERFLOW")?];
    let out_pad = (16usize.wrapping_sub((buf.as_ptr() as usize).wrapping_add(32) & 15)) & 15;
    let out_pre = 32 + out_pad + (out_off & 15);
    buf[..out_pre].fill(0xDE);
    buf[out_pre + cap..out_pre + cap + 32].fill(0xEF);
    {call}
    if in_buf[..in_pre].iter().any(|&v| v != 0xDE) || in_buf[in_pre + raw_inp.len()..in_pre + raw_inp.len() + 32].iter().any(|&v| v != 0xEF) {{
        return Err(format!("CANARY_OOB case={{name}} stage=input cap={{cap}}"));
    }}
    if &in_buf[in_pre..in_pre + raw_inp.len()] != raw_inp {{
        return Err(format!("INPUT_MUTATED case={{name}} len={{}}", raw_inp.len()));
    }}
    if buf[..out_pre].iter().any(|&v| v != 0xDE) || buf[out_pre + cap..out_pre + cap + 32].iter().any(|&v| v != 0xEF) {{
        return Err(format!("CANARY_OOB case={{name}} cap={{cap}}"));
    }}
    if ret > cap {{ return Err(format!("BAD_RET case={{name}} len={{}} ret={{ret}} cap={{cap}}", raw_inp.len())); }}
    let data = buf[out_pre..out_pre + ret].to_vec();
    if emit {{
        print!("CASE:{{name}}|in={{}}|ret={{ret}}|value={{value}}|data=", raw_inp.len());
        for v in &data {{ print!("{{v:02x}}"); }}
        println!();
    }}
    Ok((ret, value, data))
}}
fn probe(name: &str, inp: &[u8], cap: usize, fill: u8) -> Result<(), String> {{
    probe_ex(name, inp, cap, fill, 0, 0, true).map(|_| ())
}}
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("verify");
    if mode == "verify_unaligned" {{
        for &(ci, in_off, out_off) in &[(2usize, 1usize, 3usize), (3, 1, 1), (3, 0, 4), (3, 3, 5), (4, 8, 0), (4, 1, 3), (6, 7, 1)] {{
            let (base_name, inp) = CASES[ci];
            let n = inp.len();
            let cap = {cap};
            let tag = format!("{{base_name}}_unaligned_in{{in_off}}_out{{out_off}}");
            let a = match probe_ex(&tag, inp, cap, 0xA5, in_off, out_off, false) {{
                Ok(v) => v, Err(e) => {{ eprintln!("{{e}}"); std::process::exit(2); }}
            }};
            let b = match probe_ex(&tag, inp, cap, 0x5A, in_off, out_off, false) {{
                Ok(v) => v, Err(e) => {{ eprintln!("{{e}}"); std::process::exit(2); }}
            }};
            if a != b {{
                eprintln!("UNWRITTEN_POISON case={{tag}} len={{n}} ret_a={{}} ret_b={{}}", a.0, b.0);
                std::process::exit(2);
            }}
            print!("CASE:{{tag}}|in={{n}}|ret={{}}|value={{}}|data=", a.0, a.1);
            for v in &a.2 {{ print!("{{v:02x}}"); }}
            println!();
        }}
        return;
    }}
    if mode == "stress" {{
        let mut seed = 0xbadc0deu32;
        for (i, &n) in [{','.join(map(str, _stress_lengths(abi, output_capacity)))}].iter().enumerate() {{
            let offset = i % 4;
            let mut raw = vec![0u8; n + offset];
            for byte in &mut raw[offset..] {{
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = (seed >> 24) as u8;
            }}
            if let Err(e) = probe_ex(&format!("seeded_{{n}}"), &raw[offset..], {cap}, seed as u8, offset, 0, true) {{
                eprintln!("{{e}}"); std::process::exit(2);
            }}
        }}
        return;
    }}
    if mode == "bench" || mode == "verify_bench" {{
        let n = 65536usize;
        let inp: Vec<u8> = (0..n).map(|i| CASES[6].1[i % CASES[6].1.len()]).collect();
        let cap = {cap};
        if mode == "verify_bench" {{
            for off in 0..{benchmark_cases}usize {{
                let name = if off == 0 {{ "benchmark".to_owned() }} else {{ format!("benchmark_offset_{{off}}") }};
                if let Err(e) = probe(&name, &inp[off..], cap, 0) {{ eprintln!("{{e}}"); std::process::exit(2); }}
            }}
            return;
        }}
        let mut out = vec![0u8; cap];
        let mut sink = 0u64;
        for i in 0..2500usize {{ {bench} }}
        std::hint::black_box(sink); return;
    }}
    for &(name, inp) in CASES {{
        if args.get(2).map_or(false, |selected| selected != name) {{ continue; }}
        let n = inp.len();
        let cap = args.get(3).map(|v| v.parse::<usize>().unwrap()).unwrap_or_else(|| {cap});
        if let Err(e) = probe(name, inp, cap, 0xA5) {{ eprintln!("{{e}}"); std::process::exit(2); }}
    }}
}}
"""


def _parse_records(stdout: str) -> list[dict[str, Any]]:
    records = []
    for line in stdout.splitlines():
        if not line.startswith("CASE:"):
            continue
        name, *items = line[5:].split("|")
        row: dict[str, Any] = {"case": name}
        for item in items:
            key, value = item.split("=", 1)
            row[key] = int(value) if key in ("in", "ret", "value", "cap") else value
        if not {"in", "ret", "data"} <= row.keys():
            raise ValueError(f"Incomplete record for {name}")
        if row["in"] < 0 or row["ret"] < 0 or len(row["data"]) != row["ret"] * 2:
            raise ValueError(f"Invalid input/output lengths for {name}")
        records.append(row)
    return records


def _run_process(command: list[str], timeout: float, *,
                 env: dict[str, str] | None = None) -> tuple[subprocess.CompletedProcess[str] | None, str | None, str]:
    try:
        process = _exec_runner(command, timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT", f"Process exceeded {timeout:g} seconds"
    except (OSError, UnicodeError) as exc:
        return None, "EXEC_FAILED", str(exc)
    return process, None, ""


def _probe(binary: Path, args: list[str], timeout: float, *,
           env: dict[str, str] | None = None) -> tuple[list[dict[str, Any]], str | None, str]:
    process, category, error = _run_process([str(binary), *args], timeout, env=env)
    if process is None:
        return [], category, error
    try:
        records = _parse_records(process.stdout)
    except ValueError as exc:
        records, category, error = [], "EXEC_FAILED", f"Malformed verification output: {exc}"
    if process.returncode:
        # Classify on the whole stderr: with RUST_BACKTRACE set, the backtrace pushes the
        # "panicked at" line out of the truncated tail kept for display.
        full = process.stderr
        error = (full.strip()[:600] if "Sanitizer" in full or "runtime error:" in full else full.strip()[-600:]) or f"exit={process.returncode}"
        category = ("CANARY_OOB_OVERWRITE" if "CANARY_OOB" in full else
                    "INPUT_MUTATED" if "INPUT_MUTATED" in full else
                    "UNWRITTEN_OUTPUT_POISON" if "UNWRITTEN_POISON" in full else
                    "INVALID_RETURN_LENGTH" if "BAD_RET" in full else
                    "ROUNDTRIP_FAIL" if "ROUNDTRIP_FAIL" in full else
                    "CORPUS_READ_FAILED" if "CORPUS_READ_FAILED" in full else
                    "PANIC_OR_CRASH" if process.returncode < 0 or "panicked" in full else "EXEC_FAILED")
    return records, category, error


def _exact_capacity_checks(
    base_bin: Path, cand_bin: Path, base_rows: list[dict[str, Any]], timeout: float,
    corpus: str | None = None, allow_different_output: bool = False,
    candidate_rows: list[dict[str, Any]] | None = None,
    env: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], str | None, str]:
    probes = []
    candidate_lengths = {r["case"]: r["ret"] for r in candidate_rows or []}
    for row in base_rows:
        name, capacity = row["case"], row["ret"]
        candidate_capacity = candidate_lengths[name] if allow_different_output else capacity
        metadata = {"case": name, "capacity": capacity, "baseline_capacity": capacity,
                    "candidate_capacity": candidate_capacity}
        args = ["verify", name, str(capacity)] if corpus is None else ["verify", corpus, str(capacity), name]
        base, category, error = _probe(base_bin, args, timeout, env=env)
        if category or base != [row]:
            probes.append(dict(metadata, available=False,
                               reason=category or "BASELINE_OUTPUT_CHANGED", detail=error,
                               warning="Baseline does not establish this capacity contract; candidate exact-capacity check unavailable."))
            continue
        args = ["verify", name, str(candidate_capacity)] if corpus is None else ["verify", corpus, str(candidate_capacity), name]
        cand, category, error = _probe(cand_bin, args, timeout, env=env)
        matches = len(cand) == 1 and (allow_different_output or cand == base)
        probes.append(dict(metadata, available=True, passed=not category and matches))
        if category or not matches:
            return probes, "CANDIDATE_" + (category or "VALUE_MISMATCH"), error or f"Exact-capacity output differs for {name}"
    return probes, None, ""


def _classify_failures(passed: list[str], failed: list[dict[str, str]], exit_code: int) -> tuple[str, str]:
    if exit_code < 0 or exit_code >= 128 or any("PANIC" in f["detail"] for f in failed):
        return "PANIC_OR_CRASH", "Candidate panicked or crashed."
    if not failed:
        return "EXEC_FAILED", f"Differential harness did not complete its cases (exit_code={exit_code})."
    if any("CANARY_OOB" in f["detail"] for f in failed):
        return "CANARY_OOB_OVERWRITE", "Candidate overwrote the supplied output capacity guards."
    names = {f["case"] for f in failed}
    if names & {"empty_0b", "tiny_1b", "subvec_15b"} and {"aligned_64b", "odd_prime_79b"} <= set(passed):
        return "EMPTY_OR_SUB_VECTOR_BUG", f"Candidate differs on short/empty inputs: {sorted(names)}."
    if "aligned_64b" in passed and names & {"odd_prime_79b", "mixed_text_and_noise_521b"}:
        return "ODD_TAIL_MASK_BUG", f"Candidate differs on nonaligned tails: {sorted(names)}."
    if names == {"rle_overlap_257b"}:
        return "OVERLAP_RLE_CORRUPTION", "Candidate differs on periodic RLE input."
    return "VALUE_MISMATCH", f"Candidate differs in {len(failed)} edge-case regimes."


def run_differential_micro_fuzz(
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    function_name: str,
    abi: str = "byte_transform",
    run_abba_on_pass: bool = True,
    abba_rounds: int = 2,
    output_capacity: int | None = None,
    timeout_seconds: float = 15,
    check_unaligned: bool = False,
) -> DiffTestVerdict:
    """Compare isolated implementations; report invalid reference contracts separately."""
    provenance = _capacity_provenance(output_capacity)
    if abi not in ("byte_transform", "byte_reduce"):
        raise ValueError("abi must be byte_transform or byte_reduce")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    base_p, cand_p = Path(baseline_path).resolve(), Path(candidate_path).resolve()
    is_rust = base_p.suffix == ".rs"
    probes: list[dict[str, Any]] = []

    def failure(category: str, summary: str) -> DiffTestVerdict:
        return DiffTestVerdict(False, False, category, summary, capacity_provenance=provenance,
                               exact_capacity_available=all(p["available"] for p in probes) if probes else None,
                               exact_capacity_probes=probes)

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        binaries = []
        rows = []
        expected = [name for name, _ in _edge_corpora()]
        for role, source in (("BASELINE", base_p), ("CANDIDATE", cand_p)):
            directory = td / role.lower()
            directory.mkdir()
            extension = "rs" if is_rust else "c"
            try:
                (directory / f"implementation.{extension}").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                return failure(role + "_SOURCE_READ_FAILED", str(exc))
            driver = directory / f"main.{extension}"
            render = _synthesize_rust_diff_driver if is_rust else _synthesize_c_diff_driver
            driver.write_text(render(function_name, abi, output_capacity), encoding="utf-8")
            binary = directory / "harness"
            command = ([shutil.which("rustc") or "rustc", "--edition", "2021", "-C", "opt-level=3"] if is_rust
                       else [shutil.which("clang") or "clang", "-O3"])
            process, category, error = _run_process([*command, str(driver), "-o", str(binary)], 30)
            if category or (process is not None and process.returncode):
                return failure(role + "_COMPILE_" + (category or "ERROR"), error or process.stderr.strip()[-600:])
            records, category, error = _probe(binary, ["verify"], timeout_seconds)
            if category:
                return failure(role + "_" + category, error + ("; check output capacity/API contract" if role == "BASELINE" else ""))
            if [r["case"] for r in records] != expected:
                return failure(role + "_EXEC_FAILED", "Verification did not emit all seven edge-case records.")
            if role == "BASELINE":
                provenance["case_capacities"] = {
                    row["case"]: output_capacity if output_capacity is not None else row["in"] * 2 + 4096
                    for row in records
                }
            binaries.append(binary)
            rows.append(records)
        passed, failed = [], []
        for base, cand in zip(*rows):
            if base == cand:
                passed.append(base["case"])
            else:
                failed.append({"case": base["case"], "detail": "Output bytes, value or returned length differ"})
        if failed:
            category, summary = _classify_failures(passed, failed, 2)
            return DiffTestVerdict(True, False, category, summary, passed, failed, capacity_provenance=provenance)
        if abi == "byte_transform":
            probes, category, error = _exact_capacity_checks(*binaries, rows[0], timeout_seconds)
            if category:
                return failure(category, error)
        if check_unaligned:
            u_base, u_cat_b, u_err_b = _probe(binaries[0], ["verify_unaligned"], timeout_seconds)
            if u_cat_b or len(u_base) != 7:
                return failure("BASELINE_" + (u_cat_b or "EXEC_FAILED"), u_err_b or "Baseline unaligned slice verification failed")
            u_cand, u_cat_c, u_err_c = _probe(binaries[1], ["verify_unaligned"], timeout_seconds)
            if u_cat_c in ("TIMEOUT", "EXEC_FAILED", "CORPUS_READ_FAILED"):
                return failure("CANDIDATE_" + u_cat_c, u_err_c or "Candidate unaligned slice verification failed")
            if u_cat_c:
                cat_u = u_cat_c if u_cat_c in ("CANARY_OOB_OVERWRITE", "UNWRITTEN_OUTPUT_POISON", "INPUT_MUTATED") else "UNALIGNED_SLICE_OFFSET_BUG"
                return DiffTestVerdict(
                    True,
                    False,
                    cat_u,
                    f"Failed sub-16B unaligned slice-offset canary ({u_cat_c}): {u_err_c}",
                    passed,
                    [{"case": "verify_unaligned", "detail": u_err_c or u_cat_c}],
                    capacity_provenance=provenance,
                    exact_capacity_available=all(p["available"] for p in probes) if probes else None,
                    exact_capacity_probes=probes,
                )
            if len(u_cand) != len(u_base):
                return failure("CANDIDATE_EXEC_FAILED", "Candidate did not emit all unaligned slice verification records")
            u_failed = [
                {"case": b_row["case"], "detail": "Output bytes, value or returned length differ on sub-16B unaligned slice offset"}
                for b_row, c_row in zip(u_base, u_cand) if b_row != c_row
            ]
            if u_failed:
                return DiffTestVerdict(
                    True,
                    False,
                    "UNALIGNED_SLICE_OFFSET_BUG",
                    f"PASSED 16B-aligned cases, but FAILED sub-16B unaligned slice offsets: {[f['case'] for f in u_failed]}. "
                    "Inspect over-aligned SIMD/word pointer casts, `align_to` prefix/suffix handling, or `(uintptr_t(ptr) & 15)` alignment peeling.",
                    passed,
                    u_failed,
                    capacity_provenance=provenance,
                    exact_capacity_available=all(p["available"] for p in probes) if probes else None,
                    exact_capacity_probes=probes,
                )
        # Verify the optimized builds too. Sanitizer binaries are never timed.
        expected_stress = [f"seeded_{n}" for n in _stress_lengths(abi, output_capacity)]
        reference = None
        for role, binary, edge_rows in zip(("BASELINE", "CANDIDATE"), binaries, rows):
            stress, category, error = _probe(binary, ["stress"], timeout_seconds)
            if category or [r["case"] for r in stress] != expected_stress:
                return failure(role + "_" + (category or "EXEC_FAILED"), error or "Incomplete seeded cases")
            if reference is None:
                reference = stress
            for base, actual in zip(reference, stress):
                if base != actual:
                    return failure("VALUE_MISMATCH", f"Outputs differ on {base['case']}")
            if not is_rust:
                instrumented = binary.with_name("sanitized")
                process, category, error = _run_process([
                    shutil.which("clang") or "clang", "-O1", *_SANITIZER_FLAGS,
                    str(binary.with_name("main.c")), "-o", str(instrumented)], 30)
                if category or process.returncode:
                    return failure(role + "_SANITIZER_BUILD_FAILED", error or process.stderr[:600])
                san_modes: list[tuple[str, list[dict[str, Any]]]] = [("edges", edge_rows), ("stress", stress)]
                if check_unaligned:
                    san_modes.append(("verify_unaligned", u_base if role == "BASELINE" else u_cand))
                for mode, expected_rows in san_modes:
                    checked, category, error = _probe(instrumented, [mode], timeout_seconds)
                    if category or checked != expected_rows:
                        return failure(role + "_SANITIZER_FAILED", error or f"Instrumented {mode} output differs")
        provenance["seeded_inputs"] = expected_stress
        provenance["sanitizers"] = [] if is_rust else ["address", "undefined"]
        abba = None
        if run_abba_on_pass:
            bench_rows = []
            for role, binary in zip(("BASELINE", "CANDIDATE"), binaries):
                records, category, error = _probe(binary, ["verify_bench"], timeout_seconds)
                expected_bench = ["benchmark"] + ([f"benchmark_offset_{off}" for off in range(1, 4)] if abi == "byte_reduce" else [])
                if category or [row["case"] for row in records] != expected_bench:
                    return failure(role + "_BENCHMARK_" + (category or "EXEC_FAILED"), error or "Missing benchmark verification")
                if not is_rust:
                    # The periodic timing corpus and its offsets exercise paths
                    # that the seeded and edge inputs may never reach.
                    checked, category, error = _probe(binary.with_name("sanitized"), ["verify_bench"], timeout_seconds)
                    if category or checked != records:
                        return failure(role + "_SANITIZER_FAILED", error or "Instrumented benchmark output differs")
                bench_rows.append(records)
            if bench_rows[0] != bench_rows[1]:
                return failure("VALUE_MISMATCH", "Outputs differ on the shared benchmark corpus.")
            try:
                abba = run_abba_comparison([str(binaries[0]), "bench"], [str(binaries[1]), "bench"],
                                           rounds=abba_rounds, baseline_label="baseline", candidate_label="candidate",
                                           fixed_work=True, control=abba_rounds >= 5, timeout_s=timeout_seconds)
            except (OSError, subprocess.SubprocessError) as exc:
                result = failure("BENCHMARK_TIMEOUT" if isinstance(exc, subprocess.TimeoutExpired) else "BENCHMARK_EXEC_FAILED", str(exc))
                result.parity_passed = True
                result.cases_passed = passed
                return result
            if abba is not None and not abba.ok:
                result = failure("BENCHMARK_" + abba.verdict, "; ".join(abba.warnings) or abba.verdict)
                result.parity_passed = True
                result.cases_passed = passed
                result.abba_result = abba
                return result
        available = all(p["available"] for p in probes) if probes else None
        summary = "All 7/7 edge-case regimes passed at the reported capacity; canaries are not a memory-safety proof."
        if available is False:
            summary += " Exact-capacity checks unavailable for baseline-incompatible cases."
        return DiffTestVerdict(True, True, "NONE", summary, passed, abba_result=abba,
                               capacity_provenance=provenance, exact_capacity_available=available,
                               exact_capacity_probes=probes)
