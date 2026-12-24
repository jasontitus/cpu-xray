"""Static CPU models, with sourced product specifications separated from assumptions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CPUProfile:
    cpu_id: str
    display_name: str
    isa: str                    # "aarch64" or "x86_64"
    uarch_family: str
    llvm_mtriple: str           # e.g. "aarch64-apple-darwin", "x86_64-unknown-linux-gnu"
    llvm_mcpu: str              # `-mcpu=` for `llvm-mca` / `rustc -C target-cpu=`
    p_cores: int
    e_cores: int
    decode_width: int
    rob_entries: int
    simd_width_bits: int        # Primary vector register width (128 NEON, 256 AVX2, 512 AVX-512)
    simd_pipes: int             # Number of vector execution pipes per P-core
    simd_extensions: tuple[str, ...]
    l1i_kb: int                 # Per P-core L1 instruction cache (KiB)
    l1d_kb: int                 # Per P-core L1 data cache (KiB)
    l2_kb: int                  # Per-core or per-cluster shared L2 cache (KiB)
    l3_or_slc_mb: float         # Shared L3 or System-Level Cache (MiB)
    cache_line_bytes: int       # L1D line size (64 on x86/standard ARM; 128 fabric/L2 on Apple Silicon)
    mshrs_per_core: int         # Max outstanding L1D misses (Memory-Level Parallelism ceiling)
    loads_per_cycle: float
    stores_per_cycle: float
    l1d_latency_cycles: float
    l2_latency_cycles: float
    l3_slc_latency_cycles: float
    dram_latency_ns: float
    single_core_bw_gbs: float   # Achievable 1-thread streaming bandwidth (GB/s)
    package_dram_bw_gbs: float  # Full-socket DRAM bandwidth (GB/s)
    branch_mispredict_cycles: float
    peak_ghz: float
    specification_fields: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    model_notes: tuple[str, ...] = ()
    # Fields read from the running host (Linux sysfs topology/cache sizes) when a
    # microarchitecture-level profile is resolved as `local`. Never product specs.
    host_measured_fields: tuple[str, ...] = ()
    # Registers of `simd_width_bits` are executed as 128-bit halves, so widening
    # a 128-bit loop saves instructions but adds little vector throughput.
    splits_wide_vectors: bool = False

    @property
    def vector_datapath_bits(self) -> int:
        return 128 if self.splits_wide_vectors else self.simd_width_bits

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        identity = {"cpu_id", "display_name", "isa", "uarch_family", "llvm_mtriple",
                    "llvm_mcpu", "specification_fields", "sources", "model_notes",
                    "host_measured_fields"}
        data["provenance"] = {
            "kind": "static_model_not_host_measurement" if not self.host_measured_fields
            else "static_model_with_host_topology",
            "specification_fields": list(self.specification_fields),
            "host_measured_fields": list(self.host_measured_fields),
            "assumed_fields": [f.name for f in fields(self)
                               if f.name not in identity and f.name not in self.specification_fields
                               and f.name not in self.host_measured_fields],
            "sources": list(self.sources),
            "limitations": list(self.model_notes),
        }
        return data


CPU_PROFILES: dict[str, CPUProfile] = {
    "m1": CPUProfile(
        cpu_id="m1",
        display_name="Apple M1 (4P Firestorm + 4E Icestorm)",
        isa="aarch64",
        uarch_family="apple_firestorm",
        llvm_mtriple="aarch64-apple-darwin",
        llvm_mcpu="apple-m1",
        p_cores=4,
        e_cores=4,
        decode_width=8,
        rob_entries=630,
        simd_width_bits=128,
        simd_pipes=4,
        simd_extensions=("NEON", "DotProd", "FP16", "CRC32", "AES", "PMULL", "SHA3"),
        l1i_kb=192,
        l1d_kb=128,
        l2_kb=12288,
        l3_or_slc_mb=8.0,
        cache_line_bytes=128,
        mshrs_per_core=28,
        loads_per_cycle=3.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=16.0,
        l3_slc_latency_cycles=38.0,
        dram_latency_ns=104.0,
        single_core_bw_gbs=58.0,
        package_dram_bw_gbs=68.25,
        branch_mispredict_cycles=14.0,
        peak_ghz=3.20,
        model_notes=("SLC capacity (8 MiB) is an unverified model assumption, not a hardware measurement.",),
    ),
    "m1_ultra": CPUProfile(
        cpu_id="m1_ultra",
        display_name="Apple M1 Ultra (16P Firestorm + 4E Icestorm)",
        isa="aarch64",
        uarch_family="apple_firestorm",
        llvm_mtriple="aarch64-apple-darwin",
        llvm_mcpu="apple-m1",
        p_cores=16,
        e_cores=4,
        decode_width=8,
        rob_entries=630,
        simd_width_bits=128,
        simd_pipes=4,
        simd_extensions=("NEON", "DotProd", "FP16", "CRC32", "AES", "PMULL", "SHA3"),
        l1i_kb=192,
        l1d_kb=128,
        l2_kb=12288,
        l3_or_slc_mb=96.0,
        cache_line_bytes=128,
        mshrs_per_core=28,
        loads_per_cycle=3.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=17.0,
        l3_slc_latency_cycles=44.0,
        dram_latency_ns=115.0,
        single_core_bw_gbs=62.0,
        package_dram_bw_gbs=800.0,
        branch_mispredict_cycles=14.0,
        peak_ghz=3.22,
    ),
    "m2_max": CPUProfile(
        cpu_id="m2_max",
        display_name="Apple M2 Max (8P Avalanche + 4E Blizzard)",
        isa="aarch64",
        uarch_family="apple_avalanche",
        llvm_mtriple="aarch64-apple-darwin",
        llvm_mcpu="apple-m2",
        p_cores=8,
        e_cores=4,
        decode_width=8,
        rob_entries=630,
        simd_width_bits=128,
        simd_pipes=4,
        simd_extensions=("NEON", "DotProd", "I8MM", "BF16", "FP16", "CRC32", "AES", "PMULL", "LSE"),
        l1i_kb=192,
        l1d_kb=128,
        l2_kb=16384,
        l3_or_slc_mb=48.0,
        cache_line_bytes=128,
        mshrs_per_core=32,
        loads_per_cycle=3.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=15.0,
        l3_slc_latency_cycles=36.0,
        dram_latency_ns=98.0,
        single_core_bw_gbs=68.0,
        package_dram_bw_gbs=400.0,
        branch_mispredict_cycles=14.0,
        peak_ghz=3.68,
        model_notes=("SLC capacity (48 MiB) is an unverified model assumption, not a hardware measurement.",),
    ),
    "m4_pro": CPUProfile(
        cpu_id="m4_pro",
        display_name="Apple M4 Pro (10P + 4E ARMv9.2)",
        isa="aarch64",
        uarch_family="apple_m4",
        llvm_mtriple="aarch64-apple-darwin",
        llvm_mcpu="apple-m4",
        p_cores=10,
        e_cores=4,
        decode_width=10,
        rob_entries=800,
        simd_width_bits=128,
        simd_pipes=4,
        simd_extensions=("NEON", "SME2", "DotProd", "I8MM", "BF16", "FP16", "CSSC", "CRC32", "AES"),
        l1i_kb=192,
        l1d_kb=128,
        l2_kb=16384,
        l3_or_slc_mb=24.0,
        cache_line_bytes=128,
        mshrs_per_core=36,
        loads_per_cycle=3.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=15.0,
        l3_slc_latency_cycles=35.0,
        dram_latency_ns=92.0,
        single_core_bw_gbs=78.0,
        package_dram_bw_gbs=273.0,
        branch_mispredict_cycles=13.0,
        peak_ghz=4.51,
    ),
    "m5_max": CPUProfile(
        cpu_id="m5_max",
        display_name="Apple M5 Max (6 super + 12 performance cores)",
        isa="aarch64",
        uarch_family="apple_m5",
        llvm_mtriple="aarch64-apple-darwin",
        llvm_mcpu="apple-m5",
        p_cores=18,
        e_cores=0,
        decode_width=10,
        rob_entries=850,
        simd_width_bits=128,
        simd_pipes=4,
        simd_extensions=("NEON", "SME2", "DotProd", "I8MM", "BF16", "FP16", "CSSC", "CRC32", "AES"),
        l1i_kb=192,
        l1d_kb=128,
        l2_kb=16384,
        l3_or_slc_mb=64.0,
        cache_line_bytes=128,
        mshrs_per_core=40,
        loads_per_cycle=4.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=14.0,
        l3_slc_latency_cycles=34.0,
        dram_latency_ns=88.0,
        single_core_bw_gbs=90.0,
        package_dram_bw_gbs=614.0,
        branch_mispredict_cycles=13.0,
        peak_ghz=4.70,
        specification_fields=("p_cores", "e_cores", "package_dram_bw_gbs"),
        sources=(
            "https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/",
            "https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64Processors.td",
        ),
        model_notes=(
            "p_cores aggregates six super cores and twelve performance cores; this is not a homogeneous cluster.",
            "Apple does not specify the retained clock/cache/latency assumptions here.",
            "LLVM apple-m5 uses the shared Cyclone scheduling model, not measured M5 execution timings; older LLVM may reject it.",
        ),
    ),
    "intel_kabylake": CPUProfile(
        cpu_id="intel_kabylake",
        display_name="Intel Core i7-8809G (Kaby Lake 4C/8T, NUC8i7HVK)",
        isa="x86_64",
        uarch_family="intel_skylake",
        llvm_mtriple="x86_64-unknown-linux-gnu",
        llvm_mcpu="skylake",
        p_cores=4,
        e_cores=0,
        decode_width=4,
        rob_entries=224,
        simd_width_bits=256,
        simd_pipes=3,
        simd_extensions=("SSE4.2", "AVX2", "FMA", "BMI1", "BMI2", "POPCNT", "LZCNT", "AES-NI"),
        l1i_kb=32,
        l1d_kb=32,
        l2_kb=256,
        l3_or_slc_mb=8.0,
        cache_line_bytes=64,
        mshrs_per_core=10,
        loads_per_cycle=2.0,
        stores_per_cycle=1.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=12.0,
        l3_slc_latency_cycles=42.0,
        dram_latency_ns=72.0,
        single_core_bw_gbs=31.0,
        package_dram_bw_gbs=38.4,
        branch_mispredict_cycles=16.5,
        peak_ghz=4.20,
    ),
    "amd_zen3": CPUProfile(
        cpu_id="amd_zen3",
        display_name="AMD Zen 3 (EPYC 7763 / Ryzen 5000 class)",
        isa="x86_64",
        uarch_family="amd_zen3",
        llvm_mtriple="x86_64-unknown-linux-gnu",
        llvm_mcpu="znver3",
        p_cores=64,
        e_cores=0,
        decode_width=4,
        rob_entries=256,
        simd_width_bits=256,
        simd_pipes=4,
        simd_extensions=("AVX2", "BMI2", "FMA", "VAES", "VPCLMULQDQ"),
        l1i_kb=32,
        l1d_kb=32,
        l2_kb=512,
        l3_or_slc_mb=32.0,
        cache_line_bytes=64,
        mshrs_per_core=24,
        loads_per_cycle=3.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=12.0,
        l3_slc_latency_cycles=46.0,
        dram_latency_ns=110.0,
        single_core_bw_gbs=40.0,
        package_dram_bw_gbs=204.8,
        branch_mispredict_cycles=15.0,
        peak_ghz=3.5,
        specification_fields=("p_cores", "e_cores", "l2_kb", "l3_or_slc_mb", "peak_ghz"),
        sources=("https://www.amd.com/en/products/processors/server/epyc/7003-series/amd-epyc-7763.html",),
        model_notes=(
            "Microarchitecture-level model selected by CPUID family/model, not by product SKU.",
            "Core count, per-core L2, shared L3 and peak clock are read from this host's sysfs on Linux; "
            "latencies, MSHRs and bandwidths are unverified model assumptions.",
            "Zen 3 has no AVX-512; 256-bit AVX2 issues on four FP pipes.",
        ),
    ),
    "amd_zen4": CPUProfile(
        cpu_id="amd_zen4",
        display_name="AMD Ryzen 7 7700X (Zen 4, 8C/16T)",
        isa="x86_64",
        uarch_family="amd_zen4",
        llvm_mtriple="x86_64-unknown-linux-gnu",
        llvm_mcpu="znver4",
        p_cores=8,
        e_cores=0,
        decode_width=6,
        rob_entries=320,
        simd_width_bits=512,
        simd_pipes=4,
        simd_extensions=("AVX2", "AVX512F", "AVX512BW", "AVX512VBMI", "AVX512VBMI2", "BMI2", "GFNI"),
        l1i_kb=32,
        l1d_kb=32,
        l2_kb=1024,
        l3_or_slc_mb=32.0,
        cache_line_bytes=64,
        mshrs_per_core=32,
        loads_per_cycle=3.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=14.0,
        l3_slc_latency_cycles=46.0,
        dram_latency_ns=78.0,
        single_core_bw_gbs=44.0,
        package_dram_bw_gbs=83.2,
        branch_mispredict_cycles=15.0,
        peak_ghz=5.40,
        specification_fields=("p_cores", "e_cores", "l2_kb", "l3_or_slc_mb", "peak_ghz"),
        sources=("https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-7-7700x.html",),
        model_notes=("peak_ghz is the advertised maximum boost, not a sustained measured clock.",),
    ),
    "amd_zen5": CPUProfile(
        cpu_id="amd_zen5",
        display_name="AMD Ryzen 7 9700X (Zen 5, 8C/16T)",
        isa="x86_64",
        uarch_family="amd_zen5",
        llvm_mtriple="x86_64-unknown-linux-gnu",
        llvm_mcpu="znver5",
        p_cores=8,
        e_cores=0,
        decode_width=8,
        rob_entries=448,
        simd_width_bits=512,
        simd_pipes=4,
        simd_extensions=("AVX2", "AVX512F", "AVX512BW", "AVX512VBMI", "AVX512VBMI2", "VPCLMULQDQ", "BMI2"),
        l1i_kb=32,
        l1d_kb=48,
        l2_kb=1024,
        l3_or_slc_mb=32.0,
        cache_line_bytes=64,
        mshrs_per_core=44,
        loads_per_cycle=4.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=14.0,
        l3_slc_latency_cycles=46.0,
        dram_latency_ns=74.0,
        single_core_bw_gbs=52.0,
        package_dram_bw_gbs=89.6,
        branch_mispredict_cycles=14.0,
        peak_ghz=5.50,
        specification_fields=("p_cores", "e_cores", "l2_kb", "l3_or_slc_mb", "peak_ghz"),
        sources=("https://www.amd.com/en/products/processors/desktops/ryzen/9000-series/amd-ryzen-7-9700x.html",),
        model_notes=("peak_ghz is the advertised maximum boost, not a sustained measured clock.",),
    ),
    "neoverse_v2": CPUProfile(
        cpu_id="neoverse_v2",
        display_name="NVIDIA Grace CPU C1 (72 Neoverse V2 cores)",
        isa="aarch64",
        uarch_family="arm_neoverse_v2",
        llvm_mtriple="aarch64-unknown-linux-gnu",
        llvm_mcpu="neoverse-v2",
        p_cores=72,
        e_cores=0,
        decode_width=8,
        rob_entries=320,
        simd_width_bits=128,
        simd_pipes=4,
        simd_extensions=("NEON", "SVE2-128", "DotProd", "I8MM", "BF16", "CRC32", "LSE"),
        l1i_kb=64,
        l1d_kb=64,
        l2_kb=1024,
        l3_or_slc_mb=114.0,
        cache_line_bytes=64,
        mshrs_per_core=24,
        loads_per_cycle=3.0,
        stores_per_cycle=2.0,
        l1d_latency_cycles=4.0,
        l2_latency_cycles=11.0,
        l3_slc_latency_cycles=38.0,
        dram_latency_ns=85.0,
        single_core_bw_gbs=42.0,
        package_dram_bw_gbs=512.0,
        branch_mispredict_cycles=13.0,
        peak_ghz=3.10,
        specification_fields=("p_cores", "e_cores", "l1i_kb", "l1d_kb", "l2_kb",
                              "l3_or_slc_mb", "package_dram_bw_gbs"),
        sources=("https://www.nvidia.com/en-us/data-center/grace-cpu-superchip/",),
        model_notes=("Models one Grace CPU C1 with 120/240 GB memory, not a dual-CPU Superchip.",),
    ),
}

# Microarchitecture-level server profiles. Core counts and cache capacities vary
# by SKU (and by VM shape), so they are overlaid from host sysfs when resolved as
# `local`; the values here are placeholders for explicit cross-target analysis.
CPU_PROFILES["intel_sapphirerapids"] = CPUProfile(
    cpu_id="intel_sapphirerapids",
    display_name="Intel Xeon Scalable 4th Gen (Sapphire Rapids, Golden Cove cores)",
    isa="x86_64",
    uarch_family="intel_golden_cove_server",
    llvm_mtriple="x86_64-unknown-linux-gnu",
    llvm_mcpu="sapphirerapids",
    p_cores=56,
    e_cores=0,
    decode_width=6,
    rob_entries=512,
    simd_width_bits=512,
    simd_pipes=2,
    simd_extensions=("AVX2", "AVX512F", "AVX512BW", "AVX512VBMI", "AVX512VBMI2", "AVX512FP16",
                     "BMI2", "GFNI", "VPCLMULQDQ", "AMX"),
    l1i_kb=32,
    l1d_kb=48,
    l2_kb=2048,
    l3_or_slc_mb=105.0,
    cache_line_bytes=64,
    mshrs_per_core=16,
    loads_per_cycle=3.0,
    stores_per_cycle=2.0,
    l1d_latency_cycles=5.0,
    l2_latency_cycles=16.0,
    l3_slc_latency_cycles=110.0,
    dram_latency_ns=110.0,
    single_core_bw_gbs=20.0,
    package_dram_bw_gbs=307.0,
    branch_mispredict_cycles=17.0,
    peak_ghz=3.8,
    model_notes=(
        "Microarchitecture-level model selected by CPUID family/model, not by product SKU.",
        "Mesh L3 and DRAM latencies, bandwidths and peak clock are unverified model assumptions.",
        "512-bit operations issue on two vector pipes (ports 0+1 fused and 5); narrower vectors use three.",
    ),
)
CPU_PROFILES["intel_emeraldrapids"] = replace(
    CPU_PROFILES["intel_sapphirerapids"],
    cpu_id="intel_emeraldrapids",
    display_name="Intel Xeon Scalable 5th Gen (Emerald Rapids, Raptor Cove cores)",
    uarch_family="intel_raptor_cove_server",
    llvm_mcpu="emeraldrapids",
    p_cores=64,
    l3_or_slc_mb=320.0,
    peak_ghz=3.9,
)

# Graviton4 shares the core target, not Grace's socket topology or memory system.
CPU_PROFILES["graviton4"] = replace(
    CPU_PROFILES["neoverse_v2"],
    cpu_id="graviton4",
    display_name="AWS Graviton4 (96 Neoverse V2 cores)",
    p_cores=96,
    l2_kb=2048,
    l3_or_slc_mb=32.0,
    specification_fields=("p_cores", "e_cores", "l2_kb"),
    sources=("https://aws.amazon.com/blogs/aws/join-the-preview-for-new-memory-optimized-aws-graviton4-powered-amazon-ec2-instances-r8g/",),
    model_notes=("Only core count and per-core L2 are sourced here; other capacities and timings are inherited model assumptions, not Graviton4 measurements.",),
)

# Client, older server, efficiency-core and Arm models recognized by exact CPU
# identity. Every number here is a model assumption unless a source is named;
# topology, cache sizes and (where the driver reports it) peak clock come from
# the running host when the profile is resolved as `local`.
_UARCH_NOTE = "Microarchitecture-level model selected by CPU family/model identity, not by product SKU."
_ASSUMED_NOTE = ("Every field not listed as a specification or host-measured value is an unverified model assumption, "
                 "including widths, latencies, miss-buffer counts and bandwidths.")


def _derive(base: str, cpu_id: str, display_name: str, uarch_family: str, llvm_mcpu: str,
            *notes: str, sources: tuple[str, ...] = (), specification_fields: tuple[str, ...] = (),
            **changes: Any) -> None:
    CPU_PROFILES[cpu_id] = replace(
        CPU_PROFILES[base], cpu_id=cpu_id, display_name=display_name, uarch_family=uarch_family,
        llvm_mcpu=llvm_mcpu, sources=sources, specification_fields=specification_fields,
        model_notes=(_UARCH_NOTE, _ASSUMED_NOTE, *notes), **changes)


_AVX2_SET = ("AVX2", "FMA", "BMI1", "BMI2", "POPCNT", "LZCNT", "AES-NI")
_ICL_SET = ("AVX2", "AVX512F", "AVX512BW", "AVX512VBMI", "AVX512VBMI2", "BMI2", "GFNI", "VAES", "VPCLMULQDQ")

_derive("intel_kabylake", "intel_haswell", "Intel Haswell (4th Gen Core / Xeon v3)", "intel_haswell", "haswell",
        rob_entries=192, simd_extensions=_AVX2_SET, l2_latency_cycles=12.0, l3_slc_latency_cycles=36.0,
        single_core_bw_gbs=20.0, package_dram_bw_gbs=25.6, peak_ghz=3.9)
_derive("intel_haswell", "intel_broadwell", "Intel Broadwell (5th Gen Core / Xeon v4)", "intel_broadwell", "broadwell",
        l3_slc_latency_cycles=38.0, peak_ghz=3.7)
_derive("intel_kabylake", "intel_skylake_client", "Intel Skylake-family client (6th-10th Gen Core)",
        "intel_skylake", "skylake", simd_extensions=_AVX2_SET)
_derive("intel_kabylake", "intel_skylake_server", "Intel Xeon Scalable 1st-3rd Gen (Skylake/Cascade/Cooper Lake)",
        "intel_skylake_server", "skylake-avx512",
        "Skylake, Cascade and Cooper Lake servers share one CPUID model; code is generated for their common subset, without VNNI or BF16.",
        "Some SKUs have one 512-bit FMA unit instead of two.",
        p_cores=28, simd_width_bits=512, simd_pipes=2,
        simd_extensions=("AVX2", "AVX512F", "AVX512BW", "AVX512DQ", "AVX512VL", "BMI2", "AES-NI"),
        l2_kb=1024, l3_or_slc_mb=38.5, mshrs_per_core=12, l2_latency_cycles=14.0, l3_slc_latency_cycles=70.0,
        dram_latency_ns=90.0, single_core_bw_gbs=13.0, package_dram_bw_gbs=128.0, peak_ghz=3.8)

_SUNNY_COVE_SOURCE = "https://en.wikipedia.org/wiki/Sunny_Cove_(microarchitecture)"
_CLIENT_512_NOTE = ("Client parts have one 512-bit FMA unit (ports 0+1 fused); port 5 adds 512-bit integer and shuffle "
                    "work only. LLVM prefers 256-bit vectors for this target unless -mprefer-vector-width=512 is given.")
_derive("intel_kabylake", "intel_icelake_client", "Intel Ice Lake client (10th Gen Core, Sunny Cove)",
        "intel_sunny_cove", "icelake-client", _CLIENT_512_NOTE,
        "Latency and branch-miss values follow third-party Ice Lake i7-1065G7 measurements.",
        sources=(_SUNNY_COVE_SOURCE, "https://www.7-cpu.com/cpu/Ice_Lake.html"),
        decode_width=5, rob_entries=352, simd_width_bits=512, simd_pipes=2, simd_extensions=_ICL_SET,
        l1d_kb=48, l2_kb=512, mshrs_per_core=12, stores_per_cycle=2.0, l1d_latency_cycles=5.0,
        l2_latency_cycles=13.0, l3_slc_latency_cycles=42.0, dram_latency_ns=85.0,
        package_dram_bw_gbs=51.2, branch_mispredict_cycles=17.0, peak_ghz=3.9)
_derive("intel_icelake_client", "intel_rocketlake", "Intel Rocket Lake (11th Gen desktop, Cypress Cove)",
        "intel_cypress_cove", "rocketlake", _CLIENT_512_NOTE, p_cores=8, l3_or_slc_mb=16.0,
        l3_slc_latency_cycles=50.0, dram_latency_ns=70.0, peak_ghz=5.3)
_derive("intel_icelake_client", "intel_tigerlake", "Intel Core i7-1165G7 class (Tiger Lake 4C/8T, Willow Cove)",
        "intel_willow_cove", "tigerlake", _CLIENT_512_NOTE,
        "Core width, ROB and branch cost are carried over from Sunny Cove. L1D/L2 latencies are consistent with a "
        "pointer chase on an i7-1165G7; L3 and DRAM latencies remain assumptions.",
        sources=("https://www.intel.com/content/www/us/en/products/sku/208921/"
                 "intel-core-i71165g7-processor-12m-cache-up-to-4-70-ghz-with-ipu/specifications.html",
                 "https://en.wikipedia.org/wiki/Willow_Cove", _SUNNY_COVE_SOURCE),
        specification_fields=("p_cores", "e_cores", "l1i_kb", "l1d_kb", "l2_kb", "l3_or_slc_mb", "peak_ghz"),
        l2_kb=1280, l3_or_slc_mb=12.0, l2_latency_cycles=14.0, l3_slc_latency_cycles=50.0,
        dram_latency_ns=95.0, package_dram_bw_gbs=51.2, peak_ghz=4.7)
_derive("intel_icelake_client", "intel_icelake_server", "Intel Xeon Scalable 3rd Gen (Ice Lake, Sunny Cove)",
        "intel_sunny_cove_server", "icelake-server",
        p_cores=40, l2_kb=1280, l3_or_slc_mb=60.0, l2_latency_cycles=14.0, l3_slc_latency_cycles=70.0,
        dram_latency_ns=90.0, single_core_bw_gbs=14.0, package_dram_bw_gbs=204.8, peak_ghz=3.7)

_HYBRID_NOTE = "Models the performance core only; efficiency cores differ in width, caches and vector throughput."
_derive("intel_sapphirerapids", "intel_alderlake", "Intel Alder Lake (12th Gen Core, Golden Cove P-cores)",
        "intel_golden_cove", "alderlake", _HYBRID_NOTE, "AVX-512 is not available on hybrid client parts.",
        p_cores=8, e_cores=8, simd_width_bits=256, simd_pipes=3,
        simd_extensions=("AVX2", "FMA", "AVX-VNNI", "BMI2", "GFNI", "VAES", "VPCLMULQDQ"),
        l2_kb=1280, l3_or_slc_mb=30.0, l2_latency_cycles=15.0, l3_slc_latency_cycles=65.0,
        dram_latency_ns=80.0, single_core_bw_gbs=35.0, package_dram_bw_gbs=76.8, peak_ghz=5.2)
_derive("intel_alderlake", "intel_raptorlake", "Intel Raptor Lake (13th/14th Gen Core, Raptor Cove P-cores)",
        "intel_raptor_cove", "raptorlake", _HYBRID_NOTE, "Some SKUs with these CPUID models reuse Golden Cove cores.",
        e_cores=16, l2_kb=2048, l3_or_slc_mb=36.0, l2_latency_cycles=16.0, package_dram_bw_gbs=89.6, peak_ghz=5.8)
_derive("intel_alderlake", "intel_meteorlake", "Intel Meteor Lake (Core Ultra Series 1, Redwood Cove P-cores)",
        "intel_redwood_cove", "meteorlake", _HYBRID_NOTE, "Low-power SoC-tile cores may have no L3.",
        p_cores=6, e_cores=10, l1i_kb=64, l2_kb=2048, l3_or_slc_mb=24.0, l2_latency_cycles=16.0,
        l3_slc_latency_cycles=80.0, dram_latency_ns=120.0, peak_ghz=5.1)
_derive("intel_alderlake", "intel_arrowlake", "Intel Arrow Lake (Core Ultra Series 2, Lion Cove P-cores)",
        "intel_lion_cove", "arrowlake", _HYBRID_NOTE, "The 48 KiB first level is modeled; the 192 KiB mid-level cache is not.",
        e_cores=16, decode_width=8, rob_entries=576, simd_pipes=4, l1i_kb=64, l2_kb=3072, l3_or_slc_mb=36.0,
        l1d_latency_cycles=4.0, l2_latency_cycles=17.0, l3_slc_latency_cycles=84.0, dram_latency_ns=100.0,
        package_dram_bw_gbs=102.4, peak_ghz=5.7)
_derive("intel_arrowlake", "intel_lunarlake", "Intel Lunar Lake (Core Ultra 200V, Lion Cove P-cores)",
        "intel_lion_cove", "lunarlake", _HYBRID_NOTE, "The 48 KiB first level is modeled; the 192 KiB mid-level cache is not.",
        p_cores=4, e_cores=4, l2_kb=2560, l3_or_slc_mb=12.0, package_dram_bw_gbs=136.5, peak_ghz=5.1)
_derive("intel_sapphirerapids", "intel_graniterapids", "Intel Xeon 6 P-core (Granite Rapids, Redwood Cove)",
        "intel_redwood_cove_server", "graniterapids", p_cores=128, l1i_kb=64, l3_or_slc_mb=504.0,
        package_dram_bw_gbs=614.0, peak_ghz=3.9)
_derive("intel_alderlake", "intel_gracemont", "Intel Gracemont (Alder Lake-N, all efficiency cores)",
        "intel_gracemont", "gracemont", "256-bit AVX2 operations are split across 128-bit vector pipes.",
        "Efficiency cores are counted as the host's primary cores because it has no other kind.",
        e_cores=0, rob_entries=256, simd_pipes=1, splits_wide_vectors=True, l1i_kb=64, l1d_kb=32, l2_kb=2048, l3_or_slc_mb=6.0,
        loads_per_cycle=2.0, l1d_latency_cycles=3.0, l2_latency_cycles=17.0, package_dram_bw_gbs=38.4,
        single_core_bw_gbs=15.0, peak_ghz=3.8)
_derive("intel_gracemont", "intel_sierraforest", "Intel Xeon 6 E-core (Sierra Forest, Crestmont)",
        "intel_crestmont_server", "sierraforest", "256-bit AVX2 operations are split across 128-bit vector pipes.",
        p_cores=144, l2_kb=4096, l3_or_slc_mb=108.0, l3_slc_latency_cycles=110.0, dram_latency_ns=120.0,
        package_dram_bw_gbs=409.6, peak_ghz=3.2)

_derive("amd_zen3", "amd_zen1", "AMD Zen / Zen+ (Ryzen 1000-2000, EPYC 7001)", "amd_zen1", "znver1",
        "256-bit AVX2 operations are split into two 128-bit halves; pdep/pext are microcoded.",
        p_cores=8, rob_entries=192, simd_pipes=2, splits_wide_vectors=True, simd_extensions=_AVX2_SET, l1i_kb=64, l3_or_slc_mb=8.0, mshrs_per_core=22,
        loads_per_cycle=2.0, stores_per_cycle=1.0, l2_latency_cycles=14.0, l3_slc_latency_cycles=39.0,
        dram_latency_ns=85.0, single_core_bw_gbs=25.0, package_dram_bw_gbs=42.7, branch_mispredict_cycles=17.0,
        peak_ghz=4.3)
_derive("amd_zen1", "amd_zen2", "AMD Zen 2 (Ryzen 3000/4000, EPYC 7002)", "amd_zen2", "znver2",
        "pdep/pext are microcoded.", "L3 is shared per four-core complex.",
        rob_entries=224, simd_pipes=4, splits_wide_vectors=False, l1i_kb=32, l3_or_slc_mb=16.0, l2_latency_cycles=12.0, package_dram_bw_gbs=51.2, peak_ghz=4.6)

_derive("neoverse_v2", "arm_neoverse_v2", "Arm Neoverse V2 server (unlisted product)", "arm_neoverse_v2",
        "neoverse-v2", l3_or_slc_mb=32.0, p_cores=64)
_NEON_SET = ("NEON", "DotProd", "FP16", "CRC32", "LSE", "AES", "PMULL")
_derive("neoverse_v2", "arm_neoverse_n1", "Arm Neoverse N1 (Graviton2, Ampere Altra)", "arm_neoverse_n1", "neoverse-n1",
        p_cores=64, decode_width=4, rob_entries=128, simd_pipes=2, simd_extensions=_NEON_SET, l3_or_slc_mb=32.0,
        mshrs_per_core=20, loads_per_cycle=2.0, stores_per_cycle=1.0, dram_latency_ns=100.0,
        single_core_bw_gbs=20.0, package_dram_bw_gbs=204.8, peak_ghz=2.5)
_derive("neoverse_v2", "arm_neoverse_v1", "Arm Neoverse V1 (Graviton3)", "arm_neoverse_v1", "neoverse-v1",
        "Vector width is modeled as 128-bit NEON on four pipes; the core also runs 256-bit SVE on two.",
        p_cores=64, decode_width=5, rob_entries=256, simd_extensions=(*_NEON_SET, "SVE-256", "I8MM", "BF16"),
        l3_or_slc_mb=32.0, dram_latency_ns=110.0, single_core_bw_gbs=30.0, package_dram_bw_gbs=307.0, peak_ghz=2.6)
_derive("arm_neoverse_n1", "arm_neoverse_n2", "Arm Neoverse N2 (Azure Cobalt 100 class)", "arm_neoverse_n2",
        "neoverse-n2", decode_width=5, rob_entries=160, simd_extensions=(*_NEON_SET, "SVE2-128", "I8MM", "BF16"),
        p_cores=96, loads_per_cycle=3.0, stores_per_cycle=2.0, peak_ghz=3.4)
_derive("arm_neoverse_n1", "arm_cortex_a76", "Arm Cortex-A76 (Raspberry Pi 5 class)", "arm_cortex_a76", "cortex-a76",
        p_cores=4, l2_kb=512, l3_or_slc_mb=2.0, dram_latency_ns=120.0, single_core_bw_gbs=12.0,
        package_dram_bw_gbs=17.0, peak_ghz=2.4)
_derive("arm_neoverse_n1", "arm_cortex_a72", "Arm Cortex-A72 (Raspberry Pi 4 class)", "arm_cortex_a72", "cortex-a72",
        "This core has no L3; the L3 tier is modeled at the L2 capacity and latency.",
        p_cores=4, decode_width=3, simd_extensions=("NEON", "CRC32"), l1i_kb=48, l1d_kb=32, l2_kb=1024,
        l3_or_slc_mb=1.0, mshrs_per_core=6, loads_per_cycle=1.0, l2_latency_cycles=20.0, l3_slc_latency_cycles=20.0,
        dram_latency_ns=150.0, single_core_bw_gbs=4.0, package_dram_bw_gbs=8.0, branch_mispredict_cycles=15.0,
        peak_ghz=1.8)

HOST_CPUS_ENV = "CPU_XRAY_HOST_CPUS"

HOST_ALIASES: dict[str, str] = {
    "m1_mini": "m1",
    "m1-mini": "m1",
    "m2-max": "m2_max",
    "m2": "m2_max",
    "m4-mini": "m4_pro",
    "m4": "m4_pro",
    "m5": "m5_max",
    "nuc": "intel_kabylake",
    "nuc8i7hvk": "intel_kabylake",
    "i7-8809g": "intel_kabylake",
    "skylake": "intel_kabylake",
    "kabylake": "intel_kabylake",
    "x86": "intel_kabylake",
    "x86_64": "intel_kabylake",
    "zen3": "amd_zen3",
    "milan": "amd_zen3",
    "zen4": "amd_zen4",
    "zen5": "amd_zen5",
    "graviton4": "graviton4",
    "grace": "neoverse_v2",
    "spr": "intel_sapphirerapids",
    "sapphirerapids": "intel_sapphirerapids",
    "emr": "intel_emeraldrapids",
    "emeraldrapids": "intel_emeraldrapids",
    "haswell": "intel_haswell",
    "broadwell": "intel_broadwell",
    "skx": "intel_skylake_server",
    "cascadelake": "intel_skylake_server",
    "icelake": "intel_icelake_client",
    "icx": "intel_icelake_server",
    "rocketlake": "intel_rocketlake",
    "tgl": "intel_tigerlake",
    "tigerlake": "intel_tigerlake",
    "i7-1165g7": "intel_tigerlake",
    "alderlake": "intel_alderlake",
    "raptorlake": "intel_raptorlake",
    "meteorlake": "intel_meteorlake",
    "arrowlake": "intel_arrowlake",
    "lunarlake": "intel_lunarlake",
    "gnr": "intel_graniterapids",
    "graniterapids": "intel_graniterapids",
    "gracemont": "intel_gracemont",
    "sierraforest": "intel_sierraforest",
    "zen1": "amd_zen1",
    "zen2": "amd_zen2",
    "rome": "amd_zen2",
    "graviton2": "arm_neoverse_n1",
    "graviton3": "arm_neoverse_v1",
    "cobalt100": "arm_neoverse_n2",
    "rpi4": "arm_cortex_a72",
    "rpi5": "arm_cortex_a76",
}

# (vendor_id, cpu family, model) -> microarchitecture profile. Matched only on
# exact CPUID identity; unknown models stay unsupported rather than guessed.
# Intel models: Linux arch/x86/include/asm/intel-family.h. AMD models: ranges on
# which Linux arch/x86/kernel/cpu/amd.c and LLVM TargetParser/Host.cpp agree.
_INTEL_FAMILY6: dict[str, tuple[int, ...]] = {
    "intel_haswell": (0x3C, 0x3F, 0x45, 0x46),
    "intel_broadwell": (0x3D, 0x47, 0x4F, 0x56),
    "intel_skylake_client": (0x4E, 0x5E, 0x8E, 0x9E, 0xA5, 0xA6),
    "intel_skylake_server": (0x55,),
    "intel_icelake_client": (0x7D, 0x7E),
    "intel_icelake_server": (0x6A, 0x6C),
    "intel_rocketlake": (0xA7,),
    "intel_tigerlake": (0x8C, 0x8D),
    "intel_alderlake": (0x97, 0x9A),
    "intel_raptorlake": (0xB7, 0xBA, 0xBF),
    "intel_meteorlake": (0xAA, 0xAC),
    "intel_arrowlake": (0xC5, 0xC6),
    "intel_lunarlake": (0xBD,),
    "intel_sapphirerapids": (0x8F,),
    "intel_emeraldrapids": (0xCF,),
    "intel_graniterapids": (0xAD, 0xAE),
    "intel_gracemont": (0xBE,),
    "intel_sierraforest": (0xAF,),
}
_AMD_MODEL_RANGES: tuple[tuple[int, int, int, str], ...] = (
    (0x17, 0x00, 0x2F, "amd_zen1"),
    (0x17, 0x30, 0x3F, "amd_zen2"),
    (0x17, 0x47, 0x47, "amd_zen2"),
    (0x17, 0x60, 0x7F, "amd_zen2"),
    (0x17, 0x90, 0x91, "amd_zen2"),
    (0x17, 0xA0, 0xAF, "amd_zen2"),
    (0x19, 0x00, 0x0F, "amd_zen3"),
    (0x19, 0x20, 0x5F, "amd_zen3"),
    (0x19, 0x10, 0x1F, "amd_zen4"),
    (0x19, 0x60, 0x7F, "amd_zen4"),
    (0x19, 0xA0, 0xAF, "amd_zen4"),
    # Mobile parts in these ranges run 512-bit operations on narrower datapaths.
    (0x1A, 0x00, 0x2F, "amd_zen5"),
    (0x1A, 0x40, 0x4F, "amd_zen5"),
    (0x1A, 0x60, 0x77, "amd_zen5"),
    (0x1A, 0xD0, 0xD7, "amd_zen5"),
)
_LINUX_UARCH_MODELS: dict[tuple[str, int, int], str] = {
    **{("GenuineIntel", 6, model): cpu_id for cpu_id, models in _INTEL_FAMILY6.items() for model in models},
    **{("AuthenticAMD", family, model): cpu_id for family, first, last, cpu_id in _AMD_MODEL_RANGES
       for model in range(first, last + 1)},
}
# (implementer, part) from /proc/cpuinfo: Linux arch/arm64/include/asm/cputype.h.
_LINUX_ARM_PARTS: dict[tuple[int, int], str] = {
    (0x41, 0xD08): "arm_cortex_a72",
    (0x41, 0xD0B): "arm_cortex_a76",
    (0x41, 0xD0C): "arm_neoverse_n1",
    (0x41, 0xD40): "arm_neoverse_v1",
    (0x41, 0xD49): "arm_neoverse_n2",
    (0x6D, 0xD49): "arm_neoverse_n2",
    (0x41, 0xD4F): "arm_neoverse_v2",
}
# Exact product names whose profile already describes that SKU.
_EXACT_PRODUCTS = {
    "amd ryzen 7 7700x 8-core processor": "amd_zen4",
    "amd ryzen 7 9700x 8-core processor": "amd_zen5",
    "intel(r) core(tm) i7-8809g cpu @ 3.10ghz": "intel_kabylake",
    "11th gen intel(r) core(tm) i7-1165g7 @ 2.80ghz": "intel_tigerlake",
    "nvidia grace": "neoverse_v2",
    "aws graviton4": "graviton4",
}
_UARCH_LEVEL_PROFILES = frozenset(_LINUX_UARCH_MODELS.values()) | frozenset(_LINUX_ARM_PARTS.values())


def _linux_cpuinfo() -> dict[str, str]:
    """First processor block of /proc/cpuinfo, keys lower-cased."""
    info: dict[str, str] = {}
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                if info:
                    break
                continue
            key, sep, value = line.partition(":")
            if sep:
                info.setdefault(key.strip().lower(), value.strip())
    return info


def _linux_arm_cores() -> set[tuple[int, int]]:
    """Every distinct (implementer, part) on the host; empty when not reported."""
    cores: set[tuple[int, int]] = set()
    implementer: int | None = None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                key, _, value = line.partition(":")
                key = key.strip().lower()
                if key == "cpu implementer":
                    implementer = int(value.strip(), 16)
                elif key == "cpu part" and implementer is not None:
                    cores.add((implementer, int(value.strip(), 16)))
    except (OSError, ValueError):
        return set()
    return cores


# Profile extension names -> /proc/cpuinfo flags. AMX and AVX512FP16 are omitted:
# compilers do not emit them for ordinary code, and older kernels do not list them.
_CPUINFO_FLAGS = {
    "AVX2": "avx2", "FMA": "fma", "BMI1": "bmi1", "BMI2": "bmi2", "AVX512F": "avx512f", "AVX512BW": "avx512bw",
    "AVX512DQ": "avx512dq", "AVX512VL": "avx512vl", "AVX512VBMI": "avx512vbmi", "AVX512VBMI2": "avx512_vbmi2",
    "GFNI": "gfni", "VAES": "vaes", "VPCLMULQDQ": "vpclmulqdq",
}


def _missing_vector_flags(cpu_id: str, cpuinfo: dict[str, str]) -> list[str]:
    """Vector features the profile generates code for but this host does not expose."""
    if "flags" not in cpuinfo:
        return []
    flags = set(cpuinfo["flags"].split())
    needed = [_CPUINFO_FLAGS[name] for name in CPU_PROFILES[cpu_id].simd_extensions if name in _CPUINFO_FLAGS]
    return [flag for flag in needed if flag not in flags]


def _cpu_list(path: Path) -> set[int]:
    """Parse a sysfs CPU list such as ``0-7,16``; empty if absent or malformed."""
    cpus: set[int] = set()
    try:
        for part in path.read_text().strip().split(","):
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    except (OSError, ValueError):
        return set()
    return cpus


def _sysfs_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _sysfs_cache_kb(cpu_dir: Path, level: int, kind: str | None) -> int | None:
    for index in sorted(cpu_dir.glob("cache/index*")):
        if _sysfs_int(index / "level") != level:
            continue
        try:
            cache_type = (index / "type").read_text().strip()
            size = (index / "size").read_text().strip()
        except OSError:
            continue
        if kind is not None and cache_type not in (kind, "Unified"):
            continue
        multiplier = {"K": 1, "M": 1024, "G": 1024 * 1024}.get(size[-1:].upper())
        try:
            return int(size[:-1]) * multiplier if multiplier else int(size) // 1024
        except ValueError:
            return None
    return None


def _overlay_host_topology(profile: CPUProfile, sysfs_root: Path = Path("/sys/devices/system/cpu")) -> CPUProfile:
    """Replace SKU-dependent fields with this host's sysfs values where readable."""
    updates: dict[str, Any] = {}
    notes: list[str] = []
    # Hybrid Intel hosts list their P-cores under the `cpu_core` PMU; every other
    # core, whatever its PMU is called, is an efficiency core.
    performance = _cpu_list(sysfs_root.parent.parent / "cpu_core" / "cpus")
    cpu0 = sysfs_root / f"cpu{min(performance) if performance else 0}"
    for field_name, level, kind in (("l1i_kb", 1, "Instruction"), ("l1d_kb", 1, "Data"), ("l2_kb", 2, None)):
        value = _sysfs_cache_kb(cpu0, level, kind)
        if value:
            updates[field_name] = value
    l3 = _sysfs_cache_kb(cpu0, 3, None)
    if l3:
        updates["l3_or_slc_mb"] = round(l3 / 1024.0, 3)
    modeled: dict[str, Any] = {}
    if not l3 and updates.get("l2_kb", 0) > profile.l3_or_slc_mb * 1024.0:
        # Keep the modeled tiers ordered; this is not a measured L3.
        modeled["l3_or_slc_mb"] = round(updates["l2_kb"] / 1024.0, 3)
        notes.append("This host reports no L3; that tier is modeled at the L2 capacity.")
    line = _sysfs_int(cpu0 / "cache" / "index0" / "coherency_line_size")
    if line:
        updates["cache_line_bytes"] = line
    # One entry per SMT sibling group. Arm firmware may restart core_id in each
    # cluster, so siblings identify a core more reliably than (package, core_id).
    cores: set[Any] = set()
    e_cores: set[Any] = set()
    for cpu in sysfs_root.glob("cpu[0-9]*"):
        package = _sysfs_int(cpu / "topology" / "physical_package_id")
        core = _sysfs_int(cpu / "topology" / "core_id")
        siblings = _cpu_list(cpu / "topology" / "thread_siblings_list")
        identity = min(siblings) if siblings else (package, core) if None not in (package, core) else None
        if identity is not None:
            (e_cores if performance and int(cpu.name[3:]) not in performance else cores).add(identity)
    if cores and (performance or not profile.e_cores):
        updates["p_cores"] = len(cores)
        updates["e_cores"] = len(e_cores)
    elif cores:
        notes.append(f"This host exposes {len(cores)} cores without their type, so the P/E split stays a model assumption.")
    # Only drivers that report the boost limit here; acpi-cpufreq may report the base clock.
    try:
        driver = (cpu0 / "cpufreq" / "scaling_driver").read_text().strip()
    except OSError:
        driver = ""
    if driver == "intel_pstate" or driver.startswith("amd-pstate") or driver.startswith("amd_pstate"):
        # Favored cores can boost higher than others; E-cores are not modeled.
        speeds = [_sysfs_int(cpu / "cpufreq" / "cpuinfo_max_freq") or 0 for cpu in sysfs_root.glob("cpu[0-9]*")
                  if not performance or int(cpu.name[3:]) in performance]
        if max(speeds, default=0) > 0:
            updates["peak_ghz"] = round(max(speeds) / 1e6, 3)
    if not updates:
        return profile
    return replace(
        profile,
        **updates, **modeled,
        host_measured_fields=tuple(sorted(updates)),
        # A value read from this host is no longer the product page's claim.
        specification_fields=tuple(name for name in profile.specification_fields if name not in updates),
        model_notes=(*profile.model_notes, *notes,
                     "Core count, cache capacities and any driver-reported peak clock were read from this host's sysfs (VM shapes may differ from bare-metal SKUs)."),
    )


def detect_local_cpu_id() -> str:
    """Recognize supported host products only; never infer a SKU from its ISA."""
    sysname = platform.system().lower()
    brand = ""
    if sysname == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True, stderr=subprocess.DEVNULL, timeout=3,
            ).strip().lower()
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Cannot detect local CPU profile: {exc}") from exc
        apple_products = {
            "apple m1": "m1", "apple m1 ultra": "m1_ultra",
            "apple m2 max": "m2_max", "apple m4 pro": "m4_pro",
            "apple m5 max": "m5_max",
        }
        if brand in apple_products:
            return apple_products[brand]
        # A virtual Mac names its core only: "apple m1 (virtual)".
        cpu_id = re.sub(r"\W+", "_", brand.removeprefix("apple ")).strip("_")
        if brand.startswith("apple ") and _UNLISTED_APPLE_ID.fullmatch(cpu_id):
            return cpu_id
    elif sysname == "linux":
        try:
            cpuinfo = _linux_cpuinfo()
        except OSError as exc:
            raise ValueError(f"Cannot detect local CPU profile: {exc}") from exc
        brand = (cpuinfo.get("model name") or cpuinfo.get("hardware") or "").lower()
        if brand in _EXACT_PRODUCTS:
            return _checked_vector_support(_EXACT_PRODUCTS[brand], cpuinfo)
        try:
            identity = (cpuinfo.get("vendor_id", ""), int(cpuinfo.get("cpu family", "")), int(cpuinfo.get("model", "")))
        except ValueError:
            identity = None
        if identity in _LINUX_UARCH_MODELS:
            return _checked_vector_support(_LINUX_UARCH_MODELS[identity], cpuinfo)
        if "cpu part" in cpuinfo and platform.machine().lower() in ("aarch64", "arm64"):
            # Mixed-core Arm hosts have no single model, so they stay unsupported.
            arm_cores = _linux_arm_cores()
            if len(arm_cores) == 1:
                core = next(iter(arm_cores))
                if core in _LINUX_ARM_PARTS:
                    return _LINUX_ARM_PARTS[core]
            brand = brand or "arm " + ",".join(f"{i:#x}/{p:#x}" for i, p in sorted(arm_cores))
    raise ValueError(f"Unsupported local CPU {brand or 'unknown'!r}; select an explicit CPU model")


def _checked_vector_support(cpu_id: str, cpuinfo: dict[str, str]) -> str:
    missing = _missing_vector_flags(cpu_id, cpuinfo)
    if missing:
        raise ValueError(
            f"Unsupported local CPU configuration: {cpu_id} code generation needs {', '.join(missing)}, which this "
            f"host does not expose (fused off or masked by a hypervisor); set {_CPU_PROFILE_ENV} to choose a model")
    return cpu_id


_UNLISTED_APPLE_ID = re.compile(r"m[1-5](_pro|_max|_ultra|_virtual)?")


def _apple_family_profile(cpu_id: str) -> CPUProfile:
    """Use host topology for unlisted variants, keeping estimates separate from exact SKUs."""
    family = cpu_id.split("_")[0]
    template = CPU_PROFILES[{"m1": "m1", "m2": "m2_max", "m3": "m2_max",
                             "m4": "m4_pro", "m5": "m5_max"}[family]]
    topology = {}
    for key, name in (("p_cores", "perflevel0.physicalcpu"), ("e_cores", "perflevel1.physicalcpu"),
                      ("l1d_kb", "perflevel0.l1dcachesize"), ("l1i_kb", "perflevel0.l1icachesize"),
                      ("l2_kb", "perflevel0.l2cachesize"), ("cache_line_bytes", "cachelinesize")):
        try:
            value = int(subprocess.check_output(["sysctl", "-n", "hw." + name], text=True,
                                                stderr=subprocess.DEVNULL, timeout=3))
        except (ValueError, OSError, subprocess.SubprocessError):
            continue
        if value > 0:
            topology[key] = value // 1024 if key.endswith("_kb") else value
    if not {"p_cores", "l1d_kb", "l2_kb"} <= topology.keys():
        raise ValueError(f"Unsupported local CPU {cpu_id}: cannot verify Apple performance-core topology")
    return replace(template, **topology, cpu_id=cpu_id, display_name="Apple " + cpu_id.replace("_", " ").title(),
                   uarch_family="apple_" + family, llvm_mcpu="apple-" + family,
                   specification_fields=(), sources=(), host_measured_fields=tuple(sorted(topology)),
                   model_notes=(f"Local topology from sysctl. Other parameters estimated using {template.cpu_id}.",))


def _local_profile() -> CPUProfile:
    cpu_id = detect_local_cpu_id()
    if cpu_id not in CPU_PROFILES and platform.system().lower() == "darwin":
        return _apple_family_profile(cpu_id)
    profile = CPU_PROFILES[cpu_id]
    # Notes on a product profile (one with sourced SKU facts) describe that product.
    product_notes = profile.model_notes if _UARCH_NOTE not in profile.model_notes and profile.sources else ()
    if cpu_id in _UARCH_LEVEL_PROFILES and platform.system().lower() == "linux":
        profile = _overlay_host_topology(profile)
        try:
            brand = _linux_cpuinfo().get("model name", "")
        except OSError:
            brand = ""
        if _EXACT_PRODUCTS.get(brand.lower()) != cpu_id:
            # The profile's product facts describe another SKU of this microarchitecture.
            profile = replace(profile, display_name=f"{brand} [{cpu_id} model]" if brand else profile.display_name,
                              specification_fields=(), sources=(),
                              model_notes=tuple(note for note in profile.model_notes if note not in product_notes)
                              + (() if _UARCH_NOTE in profile.model_notes else (_UARCH_NOTE, _ASSUMED_NOTE)))
    return profile


_CPU_PROFILE_ENV = "CPU_XRAY_CPU_PROFILE"


def _env_cpu_override() -> str | None:
    raw = os.environ.get(_CPU_PROFILE_ENV, "").strip().lower()
    return raw or None


def host_cpu_map() -> dict[str, str]:
    """Parse ``CPU_XRAY_HOST_CPUS`` (`host=cpu_profile,...`) without hard-coding machine names."""
    raw = os.environ.get(HOST_CPUS_ENV, "")
    mapping: dict[str, str] = {}
    for entry in raw.split(","):
        if "=" not in entry:
            continue
        host, cpu_key = entry.split("=", 1)
        h = host.strip().lower()
        c = cpu_key.strip().lower()
        if h:
            mapping[h] = c
    return mapping


def resolve_cpu_profile(name_or_host: str | None = None) -> CPUProfile:
    """Resolve a profile; `local`/`auto` honor an explicit ``CPU_XRAY_CPU_PROFILE`` override.

    Machine-specific hostnames can also be mapped via ``CPU_XRAY_HOST_CPUS`` (`host=cpu_profile,...`).
    Without an override or match, unknown local CPUs remain errors rather than guessed SKUs.
    """
    if name_or_host is not None and not isinstance(name_or_host, str):
        raise ValueError(f"CPU profile name must be a string or None, got {type(name_or_host).__name__}")
    local = name_or_host is None or name_or_host.strip().lower() in ("auto", "local", "host")
    if local:
        override = _env_cpu_override()
        if override is not None:
            if override in CPU_PROFILES:
                return CPU_PROFILES[override]
            if override in HOST_ALIASES:
                return CPU_PROFILES[HOST_ALIASES[override]]
            raise ValueError(
                f"Unknown {_CPU_PROFILE_ENV} value {override!r}; choose from {', '.join(CPU_PROFILES)}"
            )
        return _local_profile()
    key = name_or_host.strip().lower()
    if key in CPU_PROFILES:
        return CPU_PROFILES[key]
    env_hosts = host_cpu_map()
    if key in env_hosts:
        mapped = env_hosts[key]
        if mapped in ("auto", "local", "host"):
            return resolve_cpu_profile("local")
        if mapped in CPU_PROFILES:
            return CPU_PROFILES[mapped]
        if mapped in HOST_ALIASES:
            return CPU_PROFILES[HOST_ALIASES[mapped]]
        raise ValueError(
            f"Unknown CPU profile {mapped!r} configured in {HOST_CPUS_ENV} for host {name_or_host!r}; "
            f"choose from {', '.join(CPU_PROFILES)}"
        )
    if _UNLISTED_APPLE_ID.fullmatch(key) and platform.system().lower() == "darwin":
        try:
            own_name = detect_local_cpu_id() == key
        except ValueError:
            own_name = False
        if own_name:
            return _local_profile()
    if key in HOST_ALIASES:
        return CPU_PROFILES[HOST_ALIASES[key]]
    raise ValueError(f"Unknown CPU profile or alias {name_or_host!r}; choose from {', '.join(CPU_PROFILES)}")


def render_cpu_idiom_sheet(
    cpu: CPUProfile,
    *,
    lang: str = "rust",
    forbid_unsafe: bool = False,
    family: str = "",
) -> str:
    """Render modeled microarchitectural hypotheses and SIMD/SWAR/cache idioms."""
    dram_cyc = round(cpu.dram_latency_ns * cpu.peak_ghz)
    lines: list[str] = [
        "Static CPU model, not measured hardware: unspecified capacities, timings, widths and throughput are assumptions.",
        *cpu.model_notes,
        (
            f"Target CPU: {cpu.display_name} ({cpu.isa}, {cpu.decode_width}-wide, "
            f"SIMD={cpu.simd_width_bits}b x {cpu.simd_pipes} pipes [{','.join(cpu.simd_extensions[:5])}], "
            f"L1D={cpu.l1d_kb} KiB [{cpu.l1d_latency_cycles:.0f}c], L2={cpu.l2_kb} KiB [{cpu.l2_latency_cycles:.0f}c], "
            f"L3/SLC={cpu.l3_or_slc_mb:.0f} MiB [{cpu.l3_slc_latency_cycles:.0f}c], DRAM=~{cpu.dram_latency_ns:.0f}ns/~{dram_cyc}c)"
        ),
        (
            f"- Cache & Working-Set Budget: Keep hot random-access tables <= {int(cpu.l1d_kb * 0.75)} KiB for L1D residency "
            f"(or <= {int(cpu.l2_kb * 0.75)} KiB for L2). Above {cpu.l1d_kb} KiB, dependent pointer/index chains pay "
            f"{cpu.l2_latency_cycles:.0f}-{cpu.l3_slc_latency_cycles:.0f} cycles per serialized step unless {min(16, cpu.mshrs_per_core // 2)}+ "
            f"independent loads overlap in the {cpu.mshrs_per_core}-entry MSHR queue."
        ),
        (
            f"- Dependency & Branch Rules: Loop-carried dependency chains cap IPC at (chain_ops / chain_latency) regardless of "
            f"{cpu.decode_width}-wide issue. Unpredictable data-dependent branches cost ~{cpu.branch_mispredict_cycles:.0f} cycles; "
            "convert short data-dependent `if/else` in inner loops to branchless `select`/`csel`/`cmov` or fixed-width wildcopies when the fast path dominates."
        ),
    ]

    if cpu.llvm_mcpu.startswith("apple-"):
        lines.append("- LLVM may use a shared Cyclone scheduling model. Check dispatch width and resources before interpreting MCA cycle estimates.")
    is_rust = lang.lower() in ("rust", "rs")
    if is_rust and forbid_unsafe:
        lines.append(
            "- Safe-Rust SIMD & Bounds-Check Rules (`#![forbid(unsafe_code)]` active!): `core::arch` intrinsics are FORBIDDEN. "
            "Unlock NEON/AVX2 autovectorization and zero-bounds-check codegen via: "
            "(1) `slice.chunks_exact(64)` / `chunks_exact_mut(64)` for tiled SIMD loops + clean tail loop, "
            "(2) single outer `if let Some(win) = buf.get_mut(pos..pos + FIXED)` followed by `let arr: &mut [u8; FIXED] = win.try_into().unwrap();` to eliminate inner `panic_bounds_check` branches, "
            "and (3) 64-bit SWAR (`u64::from_le_bytes(s[..8].try_into().unwrap()) ^ ...` + `.trailing_zeros() >> 3`) for fast prefix/match scanning."
        )
    elif is_rust:
        if cpu.isa == "aarch64":
            lines.append(
                "- Rust AArch64 NEON Idioms: Prefer `chunks_exact` autovectorization first; when explicit SIMD is needed, use `core::arch::aarch64` "
                "(`vld1q_u8`, `vceqq_u8` + `vshrn_n_u16` nibble bitmask instead of missing x86 movemask, `vqtbl1q_u8` 16B LUT shuffle). "
                "Hoist slice bounds checks outside inner loops so `panic_bounds_check` never blocks LLVM loop-vectorize."
            )
        else:
            lines.append(
                "- Rust x86_64 SIMD Idioms: Guard AVX2/BMI2 paths with `#[target_feature(enable = \"avx2,bmi2\")]` or runtime `is_x86_feature_detected!`; "
                "use `_mm256_cmpeq_epi8` + `_mm256_movemask_epi8` + `.trailing_zeros()` (`tzcnt`), `_mm256_shuffle_epi8` (`vpshufb`), "
                f"and respect the {cpu.l1d_kb} KiB L1D cap (tables > {cpu.l1d_kb} KiB spill immediately into {cpu.l2_kb} KiB L2 on {cpu.display_name})."
            )
    else:
        if cpu.isa == "aarch64":
            lines.append(
                "- C/C++ AArch64 NEON Idioms: Use `<arm_neon.h>` (`vld1q_u8`, `vceqq_u8` + `vshrn_n_u16` bitmask, `vqtbl1q_u8` byte permute) "
                "and `const __restrict__` pointers so Clang vectorizes without alias runtime checks."
            )
        else:
            lines.append(
                "- C/C++ x86_64 AVX2/AVX-512 Idioms: Use `<immintrin.h>` (`_mm256_loadu_si256`, `_mm256_movemask_epi8`, `_tzcnt_u32`, `_mm256_shuffle_epi8`) "
                "and `const __restrict__` pointers; avoid cross-128b-lane shuffles on port 5 in tight loops."
            )

    fam = family.lower()
    if "lz4" in fam:
        lines.append(
            "- Codec / Matchfinder Specialization: Distinguish (a) incompressible scanning (skip/step acceleration + branchless tag reject), "
            "(b) hash-chain / match-table probing (bound table footprint to target L1D/L2 or overlap independent probes), and "
            "(c) sequence decode / wildcopy (break serial input-cursor chains and handle overlapping `offset < 16` RLE separately from `>= 16` 16B copies)."
        )

    return "\n".join(lines)
