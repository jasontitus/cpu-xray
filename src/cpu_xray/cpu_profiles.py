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
}

# (vendor_id, cpu family, model) -> microarchitecture profile. Matched only on
# exact CPUID identity; unknown models stay unsupported rather than guessed.
_LINUX_UARCH_MODELS: dict[tuple[str, int, int], str] = {
    ("GenuineIntel", 6, 143): "intel_sapphirerapids",
    ("GenuineIntel", 6, 207): "intel_emeraldrapids",
    # AMD: Milan/Vermeer (Zen 3), Genoa/Raphael (Zen 4). Exact CPUID only.
    ("AuthenticAMD", 25, 1): "amd_zen3",
    ("AuthenticAMD", 25, 33): "amd_zen3",
    ("AuthenticAMD", 25, 17): "amd_zen4",
    ("AuthenticAMD", 25, 97): "amd_zen4",
}
_UARCH_LEVEL_PROFILES = frozenset(_LINUX_UARCH_MODELS.values())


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
    cpu0 = sysfs_root / "cpu0"
    for field_name, level, kind in (("l1i_kb", 1, "Instruction"), ("l1d_kb", 1, "Data"), ("l2_kb", 2, None)):
        value = _sysfs_cache_kb(cpu0, level, kind)
        if value:
            updates[field_name] = value
    l3 = _sysfs_cache_kb(cpu0, 3, None)
    if l3:
        updates["l3_or_slc_mb"] = round(l3 / 1024.0, 3)
    line = _sysfs_int(cpu0 / "cache" / "index0" / "coherency_line_size")
    if line:
        updates["cache_line_bytes"] = line
    cores = set()
    for cpu in sysfs_root.glob("cpu[0-9]*"):
        package = _sysfs_int(cpu / "topology" / "physical_package_id")
        core = _sysfs_int(cpu / "topology" / "core_id")
        if package is not None and core is not None:
            cores.add((package, core))
    if cores:
        updates["p_cores"] = len(cores)
        updates["e_cores"] = 0
    if not updates:
        return profile
    return replace(
        profile,
        **updates,
        host_measured_fields=tuple(sorted(updates)),
        model_notes=(*profile.model_notes,
                     "Core count and cache capacities were read from this host's sysfs (VM shapes may differ from bare-metal SKUs)."),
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
        match = re.fullmatch(r"apple (m[1-5])(?: (pro|max|ultra))?", brand)
        if match:
            return brand.removeprefix("apple ").replace(" ", "_")
    elif sysname == "linux":
        try:
            cpuinfo = _linux_cpuinfo()
        except OSError as exc:
            raise ValueError(f"Cannot detect local CPU profile: {exc}") from exc
        brand = (cpuinfo.get("model name") or cpuinfo.get("hardware") or "").lower()
        try:
            identity = (cpuinfo.get("vendor_id", ""), int(cpuinfo.get("cpu family", "")), int(cpuinfo.get("model", "")))
        except ValueError:
            identity = None
        if identity in _LINUX_UARCH_MODELS:
            return _LINUX_UARCH_MODELS[identity]
    products = {
        "amd ryzen 7 7700x 8-core processor": "amd_zen4",
        "amd ryzen 7 9700x 8-core processor": "amd_zen5",
        "intel(r) core(tm) i7-8809g cpu @ 3.10ghz": "intel_kabylake",
        "nvidia grace": "neoverse_v2",
        "aws graviton4": "graviton4",
    }
    if brand in products:
        return products[brand]
    raise ValueError(f"Unsupported local CPU {brand or 'unknown'!r}; select an explicit CPU model")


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
    if cpu_id in _UARCH_LEVEL_PROFILES and platform.system().lower() == "linux":
        profile = _overlay_host_topology(profile)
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
