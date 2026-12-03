"""Unit and live sandboxed integration tests for `cpu-xray`."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from cpu_xray.autotuner import (
    apply_const_overrides,
    build_llm_optimization_prompt,
    evaluate_and_sweep_llm_response,
    parse_llm_optimization_response,
)
from cpu_xray.cost_model import (
    evaluate_cpu_cost,
    render_compact_turn2_digest,
    render_synthesis_dossier,
    render_turn1_guardrails,
)
from cpu_xray.cpu_profiles import render_cpu_idiom_sheet, resolve_cpu_profile
from cpu_xray.diff_tester import run_differential_micro_fuzz
from cpu_xray.hotspot import (
    discover_static_candidates,
    extract_optimization_chunk,
    parse_macos_sample_output,
)
from cpu_xray.ir_asm_analyzer import analyze_source_function
from cpu_xray.profiler import exec_with_counters, query_host_status


class TestCPUXRay(unittest.TestCase):
    def test_cpu_profile_resolution_and_idioms(self) -> None:
        m2 = resolve_cpu_profile("m2_max")
        nuc = resolve_cpu_profile("nuc8i7hvk")
        self.assertEqual(m2.isa, "aarch64")
        self.assertEqual(m2.l1d_kb, 128)
        self.assertEqual(nuc.isa, "x86_64")
        self.assertEqual(nuc.l1d_kb, 32)
        self.assertEqual(nuc.l2_kb, 256)

        sheet = render_cpu_idiom_sheet(m2, lang="rust", forbid_unsafe=True, family="lz4")
        self.assertIn("#![forbid(unsafe_code)]", sheet)
        self.assertIn("chunks_exact", sheet)

    def test_sample_call_graph_parser_and_amdahl(self) -> None:
        mock_sample = """
Call graph:
    100 Thread_1   DispatchQueue_1: com.apple.main-thread  (serial)
      100 start  (in dyld) + 6652  [0x18225cd7c]
        100 main  (in bench) + 80  [0x100001050]  main.rs:12
          80 compress_block  (in bench) + 140  [0x10000208c]  compress.rs:45
            65 search_chain  (in bench) + 24,32  [0x100003018]  hc.rs:210
          20 xxhash32  (in bench) + 16  [0x100004010]  xxh32.rs:30

Total number in stack (recursive counted multiple, when >=5):
"""
        rep = parse_macos_sample_output(mock_sample)
        self.assertEqual(rep.total_weight, 100.0)
        self.assertEqual(rep.hotspots[0].bare_name, "search_chain")
        self.assertAlmostEqual(rep.hotspots[0].exclusive_pct, 65.0)
        self.assertEqual(rep.hotspots[0].source_location, "hc.rs:210")
        self.assertAlmostEqual(rep.hotspots[0].amdahl_speedup_if_2_0x, 1.481, places=2)
        # `compress_block` had 80 inclusive, 65 in child => 15 exclusive!
        cb = next(h for h in rep.hotspots if h.bare_name == "compress_block")
        self.assertAlmostEqual(cb.exclusive_pct, 15.0)
        self.assertAlmostEqual(cb.inclusive_pct, 80.0)

    def test_chunk_extractor_table_footprint_and_forbid_unsafe(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\nrust-version = "1.74"\n', encoding="utf-8")
            src = root / "src"
            src.mkdir()
            (src / "lib.rs").write_text("#![forbid(unsafe_code)]\npub mod hc;\n", encoding="utf-8")
            (src / "hc.rs").write_text(
                """
const HASH_LOG: u32 = 18;
const WINDOW_MASK: usize = 0xFFFF;

pub struct MatchTables {
    head: Vec<u32>,
    chain: Vec<u16>,
}

impl MatchTables {
    pub fn new() -> Self {
        MatchTables {
            head: vec![0; 1 << HASH_LOG],
            chain: vec![0; 1 << 16],
        }
    }
}

#[inline(always)]
fn hash4(v: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH_LOG)) as usize
}

pub fn walk_chain(tbl: &MatchTables, mut pos: usize, steps: usize) -> usize {
    let mut acc = 0usize;
    for _ in 0..steps {
        pos = tbl.chain[pos & WINDOW_MASK] as usize;
        acc ^= tbl.head[hash4(pos as u32)] as usize;
    }
    acc
}
""",
                encoding="utf-8",
            )
            static_rep = discover_static_candidates(src)
            self.assertEqual(static_rep.hotspots[0].bare_name, "walk_chain")

            chunk = extract_optimization_chunk(src, "walk_chain")
            self.assertTrue(chunk.forbid_unsafe)
            self.assertEqual(chunk.msrv, "1.74")
            # 2^18 * 4B (1,048,576) + 2^16 * 2B (131,072) = 1,179,648 bytes!
            self.assertEqual(chunk.table_footprints.get("MatchTables"), (1 << 18) * 4 + (1 << 16) * 2)
            self.assertIn("fn hash4", chunk.assembled_prompt_chunk)
            self.assertIn("const HASH_LOG", chunk.assembled_prompt_chunk)

    def test_ir_asm_mca_and_5_regime_cost_model(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            rs_file = Path(d) / "kernels.rs"
            rs_file.write_text(
                """
#![forbid(unsafe_code)]

pub fn simd_tile_xor(a: &[u8], b: &[u8], out: &mut [u8]) {
    let n = a.len().min(b.len()).min(out.len());
    for ((dst, ca), cb) in out[..n].chunks_exact_mut(64).zip(a[..n].chunks_exact(64)).zip(b[..n].chunks_exact(64)) {
        let mut tmp = [0u8; 64];
        for i in 0..64 {
            tmp[i] = ca[i] ^ cb[i];
        }
        dst.copy_from_slice(&tmp);
    }
}

pub fn pointer_chase(ring: &[u32; 65536], mut idx: usize, steps: usize) -> usize {
    for _ in 0..steps {
        idx = ring[idx & 65535] as usize;
    }
    idx
}
""",
                encoding="utf-8",
            )
            p_simd = analyze_source_function(rs_file, "simd_tile_xor", cpu="m2_max")
            self.assertGreaterEqual(p_simd.max_simd_bits, 128)
            est_simd = evaluate_cpu_cost(p_simd, "m2_max", working_set_kb=32.0, forbid_unsafe=True)
            self.assertEqual(est_simd.primary_regime, "SIMD_OR_MEMORY_BANDWIDTH_BOUND")

            p_chase = analyze_source_function(rs_file, "pointer_chase", cpu="m2_max")
            self.assertTrue(p_chase.has_loop_carried_load_chain)
            if p_chase.mca.available:
                self.assertGreaterEqual(p_chase.mca.dependency_stall_ratio, 1.5)

            # At 64 KiB on M2 Max (128 KiB L1D) -> SERIAL_DEPENDENCY_LATENCY_BOUND (L1D_RESIDENT)
            est_l1 = evaluate_cpu_cost(p_chase, "m2_max", working_set_kb=64.0, forbid_unsafe=True)
            self.assertEqual(est_l1.cache_residency_tier, "L1D_RESIDENT")
            self.assertEqual(est_l1.primary_regime, "SERIAL_DEPENDENCY_LATENCY_BOUND")

            # At 1,152 KiB on M2 Max -> L2_RESIDENT; on Intel Kaby Lake (256 KiB L2) -> L3_OR_SLC_RESIDENT!
            est_m2_big = evaluate_cpu_cost(p_chase, "m2_max", working_set_kb=1152.0, forbid_unsafe=True)
            est_x86_big = evaluate_cpu_cost(p_chase, "intel_kabylake", working_set_kb=1152.0, forbid_unsafe=True)
            self.assertEqual(est_m2_big.cache_residency_tier, "L2_RESIDENT")
            self.assertEqual(est_x86_big.cache_residency_tier, "L3_OR_SLC_RESIDENT")
            self.assertEqual(est_x86_big.primary_regime, "CACHE_OR_DRAM_LATENCY_BOUND")

            t1 = render_turn1_guardrails("m2_max", lang="rust", forbid_unsafe=True, working_set_kb=1152.0)
            self.assertIn("TURN-1 GUARDRAILS", t1)
            full_d = render_synthesis_dossier(rs_file, "pointer_chase", ["m2_max", "intel_kabylake"], working_set_kb=1152.0)
            self.assertIn("Cross-CPU Regime & Cache Evaluation", full_d)

    def test_diff_tester_catches_odd_tail_bug_and_verifies_fast_simd(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            base = td / "base.rs"
            buggy = td / "buggy_tail.rs"
            fast = td / "fast_simd.rs"

            base.write_text(
                """
pub fn xor_transform(inp: &[u8], out: &mut [u8]) -> usize {
    for i in 0..inp.len() {
        out[i] = inp[i].wrapping_mul(3) ^ 0x5A;
    }
    inp.len()
}
""",
                encoding="utf-8",
            )
            # Buggy candidate forgets remainder after 16-byte chunks!
            buggy.write_text(
                """
pub fn xor_transform(inp: &[u8], out: &mut [u8]) -> usize {
    let n16 = inp.len() & !15;
    for (dst, src) in out[..n16].chunks_exact_mut(16).zip(inp[..n16].chunks_exact(16)) {
        for j in 0..16 {
            dst[j] = src[j].wrapping_mul(3) ^ 0x5A;
        }
    }
    inp.len()
}
""",
                encoding="utf-8",
            )
            fast.write_text(
                """
pub fn xor_transform(inp: &[u8], out: &mut [u8]) -> usize {
    let n = inp.len();
    let n64 = n & !63;
    for (dst, src) in out[..n64].chunks_exact_mut(64).zip(inp[..n64].chunks_exact(64)) {
        let mut tmp = [0u8; 64];
        for j in 0..64 {
            tmp[j] = src[j].wrapping_mul(3) ^ 0x5A;
        }
        dst.copy_from_slice(&tmp);
    }
    for i in n64..n {
        out[i] = inp[i].wrapping_mul(3) ^ 0x5A;
    }
    n
}
""",
                encoding="utf-8",
            )

            v_bug = run_differential_micro_fuzz(base, buggy, function_name="xor_transform", run_abba_on_pass=False)
            self.assertFalse(v_bug.parity_passed)
            self.assertEqual(v_bug.bug_category, "ODD_TAIL_MASK_BUG")

            v_ok = run_differential_micro_fuzz(base, fast, function_name="xor_transform", run_abba_on_pass=True, abba_rounds=1)
            self.assertTrue(v_ok.parity_passed)
            self.assertEqual(len(v_ok.cases_passed), 7)
            self.assertIsNotNone(v_ok.abba_result)

            t2 = render_compact_turn2_digest(buggy, "xor_transform", "m2_max", diff_verdict=v_bug)
            self.assertIn("ODD_TAIL_MASK_BUG", t2)

    def test_native_runner_host_and_exec_counters(self) -> None:
        st = query_host_status()
        self.assertTrue(st.get("ok"))
        sample = exec_with_counters(["/usr/bin/true"], label="true_probe")
        self.assertEqual(sample.exit_code, 0)
        self.assertGreater(sample.wall_ms, 0.0)

    def test_autotuner_prompt_parser_compile_gate_and_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            td = Path(d)
            (td / "lib.rs").write_text("#![forbid(unsafe_code)]\npub mod kern;\n", encoding="utf-8")
            base_rs = td / "kern.rs"
            base_rs.write_text(
                """
pub fn scale_xor(inp: &[u8], out: &mut [u8]) -> usize {
    for i in 0..inp.len() {
        out[i] = inp[i].wrapping_mul(5) ^ 0x3C;
    }
    inp.len()
}
""",
                encoding="utf-8",
            )
            prompt = build_llm_optimization_prompt(td, "scale_xor", target_cpus=["m2_max", "intel_kabylake"])
            self.assertIn("CPU X-RAY OUTPUT CONTRACT", prompt)
            self.assertIn("```tuning", prompt)

            mock_llm_reply = """
<think>Let's vectorize with a tunable tile constant and include one broken specialization to test compile-gating.</think>
Here is the tiled safe-Rust implementation:

```rust
const XRAY_TILE: usize = 32;

pub fn scale_xor(inp: &[u8], out: &mut [u8]) -> usize {
    let n = inp.len();
    let head = (n / XRAY_TILE) * XRAY_TILE;
    for (dst, src) in out[..head].chunks_exact_mut(XRAY_TILE).zip(inp[..head].chunks_exact(XRAY_TILE)) {
        let mut buf = [0u8; XRAY_TILE];
        for j in 0..XRAY_TILE {
            buf[j] = src[j].wrapping_mul(5) ^ 0x3C;
        }
        dst.copy_from_slice(&buf);
    }
    for i in head..n {
        out[i] = inp[i].wrapping_mul(5) ^ 0x3C;
    }
    n
}
```

```tuning
[
  {"label": "tile16", "defines": {"XRAY_TILE": 16}},
  {"label": "tile64", "defines": {"XRAY_TILE": 64}},
  {"label": "broken_zero", "defines": {"XRAY_TILE": -4}}
]
```
"""
            parsed = parse_llm_optimization_response(mock_llm_reply)
            self.assertTrue(parsed.ok)
            self.assertNotIn("<think>", parsed.rationale)
            self.assertEqual(len(parsed.tuning_specs), 3)
            overridden = apply_const_overrides(parsed.code, {"XRAY_TILE": 64}, lang="rust")
            self.assertIn("const XRAY_TILE: usize = 64;", overridden)

            sweep = evaluate_and_sweep_llm_response(
                mock_llm_reply,
                source_path=td,
                function_name="scale_xor",
                target_cpus=["m2_max", "intel_kabylake"],
                baseline_standalone_file=base_rs,
                diff_abi="byte_transform",
                abba_rounds=1,
            )
            self.assertTrue(sweep.ok)
            # `default` (32), `tile16`, `tile64` compile; `broken_zero` (-4 in `usize`) is filtered by compile-gate!
            self.assertEqual(sweep.parsed_variants_count, 4)
            self.assertEqual(sweep.compiling_variants_count, 3)
            self.assertTrue(sweep.parity_passed)
            self.assertIn("TURN-2 FORENSICS", sweep.turn2_prompt)


if __name__ == "__main__":
    unittest.main()
