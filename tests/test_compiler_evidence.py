"""Deterministic regressions for compiler identity, provenance, and target isolation."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import ir_asm_analyzer as analyzer
from cpu_xray.cost_model import evaluate_cpu_cost, render_compact_turn2_digest, render_synthesis_dossier
from cpu_xray.cpu_profiles import resolve_cpu_profile


def profile(cpu_id="m2_max", cycles=7.0):
    cpu = resolve_cpu_profile(cpu_id)
    return analyzer.StaticCodeProfile(
        function_name="work", matched_symbol="work", compile_backend=f"synthetic_{cpu.isa}",
        isa=cpu.isa, target_cpu_id=cpu.cpu_id, num_basic_blocks=2, num_loops=1,
        asm_total_insns=4, max_simd_bits=128 if cpu.isa == "aarch64" else 256,
        loop_max_simd_bits=128 if cpu.isa == "aarch64" else 256,
        compile_provenance={
            "kind": "synthetic_standalone", "production_equivalent": False,
            "limitations": "Standalone O3; no release configuration or ThinLTO context.",
            "compiler_version": "test compiler 1", "flags": ["-O3"],
        },
        mca=analyzer.MCALoopSimulation(
            available=True, mcpu=cpu.llvm_mcpu, effective_mcpu=cpu.llvm_mcpu,
            selection_method="cfg_cycle",
            mtriple=cpu.llvm_mtriple, mca_cycles_per_iter=cycles,
            mca_block_rthroughput=cycles, mca_ipc=2.0, loop_asm_insns=4,
            loop_asm_preview=["add x0, x0, #1"],
        ),
    )


class SymbolEvidenceTests(unittest.TestCase):
    def test_module_and_substring_are_not_function_identity(self):
        symbols = ["crate::codec::other", "crate::codec::decode_fast"]
        with patch.object(analyzer, "demangle_symbols", return_value=dict(zip(symbols, symbols))):
            self.assertIsNone(analyzer._select_best_symbol(symbols, "decode", "codec"))

    def test_overloads_and_monomorphizations_remain_ambiguous(self):
        for demangled in (("crate::codec::decode<u8>", "crate::codec::decode<u16>"),
                          ("codec::decode(int)", "codec::decode(long)")):
            with self.subTest(demangled=demangled), patch.object(
                analyzer, "demangle_symbols", return_value=dict(zip(("a", "b"), demangled))
            ):
                self.assertIsNone(analyzer._select_best_symbol(["a", "b"], "decode", "codec"))
                self.assertIsNone(analyzer._select_best_symbol(["a", "b"], "codec::decode", "codec"))

    def test_qualified_generic_identity_accepts_unique_instantiation(self):
        for demangled in ("crate::codec::decode<u8>", "crate::codec::decode<Vec<u8>>"):
            with self.subTest(demangled=demangled), patch.object(
                analyzer, "demangle_symbols", return_value={"a": demangled}
            ):
                self.assertEqual(analyzer._select_best_symbol(["a"], "codec::decode"), "a")

    def test_explicit_specializations_and_overloads_are_not_erased(self):
        cases = (
            ("crate::codec::decode<u8>", "codec::decode<u16>", "codec::decode<u8>"),
            ("crate::codec::decode<u8>", "decode<u16>", "decode<u8>"),
            ("crate::codec::decode(int)", "codec::decode(long)", "codec::decode(int)"),
            ("crate::codec::decode(int)", "decode(long)", "decode(int)"),
            ("crate::codec::decode<u8>(int)", "codec::decode<u16>", "codec::decode<u8>"),
            ("crate::codec::decode(Vec<u8>)", "codec::decode(Vec)", "codec::decode(Vec<u8>)"),
        )
        for demangled, wrong_request, matching_request in cases:
            with self.subTest(demangled=demangled), patch.object(
                analyzer, "demangle_symbols", return_value={"a": demangled}
            ):
                self.assertIsNone(analyzer._select_best_symbol(["a"], wrong_request))
                self.assertEqual(analyzer._select_best_symbol(["a"], matching_request), "a")

    def test_qualified_request_cannot_select_another_module(self):
        with patch.object(analyzer, "demangle_symbols", return_value={"a": "crate::other::decode"}):
            self.assertIsNone(analyzer._select_best_symbol(["a"], "codec::decode"))

    def test_module_hint_only_disambiguates_matching_identities(self):
        mapping = {"a": "crate::codec::decode", "b": "crate::other::decode"}
        with patch.object(analyzer, "demangle_symbols", return_value=mapping):
            self.assertIsNone(analyzer._select_best_symbol(list(mapping), "decode"))
            self.assertEqual(analyzer._select_best_symbol(list(mapping), "decode", "codec"), "a")
            self.assertEqual(analyzer._select_best_symbol(list(mapping), "codec::decode"), "a")

    def test_missing_function_returns_unavailable_not_neighbor(self):
        ir = 'target triple = "aarch64-apple-darwin"\ndefine i32 @decode_fast() {\n ret i32 1\n}\n'
        asm = "decode_fast:\n.cfi_startproc\n mov w0, #1\n ret\n.cfi_endproc\n"
        with patch.object(analyzer, "compile_source_to_ir_and_asm", return_value=(ir, asm, [], "clang_O3_aarch64")), patch.object(
            analyzer, "demangle_symbols", side_effect=lambda names: dict(zip(names, names))
        ):
            result = analyzer.analyze_source_function("codec.c", "decode", cpu="m2_max")
        self.assertFalse(result.available)
        self.assertEqual(result.matched_symbol, "")
        self.assertIn("identity", result.unavailable_reason)


class CompileCacheTests(unittest.TestCase):
    def test_header_paths_context_and_compiler_version_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "work.c"
            header = root / "value with spaces.h"
            source.write_text('#include "value with spaces.h"\n#line 1 "virtual-input.c"\nint work(void) { return VALUE; }\n')
            header.write_text("#define VALUE 1\n")
            version = [1]

            def run(command, **kwargs):
                if "--version" in command:
                    return subprocess.CompletedProcess(command, 0, f"clang {version[0]}", "")
                input_path = Path(command[command.index("-E") + 1]) if "-E" in command else Path(command[command.index("-o") - 1])
                dependency = input_path.parent / "value with spaces.h"
                if "-E" in command:
                    def escape(path):
                        return str(path).replace("\\", "\\\\").replace(" ", "\\ ").replace("#", "\\#").replace("$", "$$")
                    depfile = Path(command[command.index("-MF") + 1])
                    depfile.write_text(f"cpu_xray: {escape(input_path)} \\\n  {escape(dependency)}\n")
                    text = '# 1 "virtual-input.c"\nint work(void);\n'
                    return subprocess.CompletedProcess(command, 0, text, "")
                output = Path(command[command.index("-o") + 1])
                value = dependency.read_text().split()[-1]
                output.write_text(f"value={value};compiler={version[0]};source={input_path}")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch.object(analyzer, "_find_llvm_tool", return_value="/mock/clang"), patch.object(
                analyzer, "_get_cache_root", return_value=root / "cache"
            ), patch.object(analyzer.subprocess, "run", side_effect=run):
                provenance = {}
                first = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max", provenance=provenance)
                self.assertIn("value=1", first[0])
                self.assertEqual(first, analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max"))
                header.write_text("#define VALUE 2\n")
                changed = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max")
                self.assertIn("value=2", changed[0])
                version[0] = 2
                upgraded = analyzer.compile_source_to_ir_and_asm(source, cpu="m2_max")
                self.assertIn("compiler=2", upgraded[0])
                other = root / "other"
                other.mkdir()
                other_source = other / "work.c"
                other_source.write_text(source.read_text())
                (other / "value with spaces.h").write_text("#define VALUE 9\n")
                relocated = analyzer.compile_source_to_ir_and_asm(other_source, cpu="m2_max")
                self.assertIn("value=9", relocated[0])
                self.assertIn(str(other_source), relocated[0])
                self.assertIn(str(header.resolve()), provenance["dependency_paths"])
                self.assertFalse(provenance["production_equivalent"])
                self.assertIn("ThinLTO", provenance["limitations"])

    def test_dependency_filenames_preserve_make_escapes(self):
        dependencies = analyzer._parse_make_dependencies(
            "cpu_xray: /src/work.c \\\n /src/header\\ with\\ spaces.h "
            "/src/quote's.h /src/hash\\#.h /src/cash$$.h\n"
        )
        self.assertEqual(dependencies, [
            "/src/work.c", "/src/header with spaces.h", "/src/quote's.h", "/src/hash#.h", "/src/cash$.h",
        ])

    def test_failed_target_compile_does_not_retry_host_codegen(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "work.c"
            source.write_text("int work(void) { return 1; }")

            def run(command, **kwargs):
                if "--version" in command:
                    return subprocess.CompletedProcess(command, 0, "clang 1", "")
                if "-E" in command:
                    Path(command[command.index("-MF") + 1]).write_text(f"cpu_xray: {source}\n")
                    return subprocess.CompletedProcess(command, 0, source.read_text(), "")
                if "-target" not in command:
                    self.fail("Compiler silently retried the host target")
                return subprocess.CompletedProcess(command, 1, "", "unsupported target")

            with patch.object(analyzer, "_find_llvm_tool", return_value="/mock/clang"), patch.object(
                analyzer, "_get_cache_root", return_value=Path(tmp) / "cache"
            ), patch.object(analyzer.subprocess, "run", side_effect=run):
                result = analyzer.analyze_source_function(source, "work", cpu="intel_kabylake")
            self.assertFalse(result.available)
            self.assertIn("intel_kabylake", result.unavailable_reason)
            self.assertFalse(evaluate_cpu_cost(result, "intel_kabylake").ranking_eligible)


    def test_rust_proxy_invocation_and_synthetic_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "work.rs"
            source.write_text("pub fn work() -> u32 { 1 }")
            proxy = root / "rustc"
            rustup = root / "rustup"
            rustup.write_text("")
            proxy.symlink_to(rustup)

            def run(command, **kwargs):
                self.assertEqual(Path(command[0]).name, "rustc")
                if "--version" in command:
                    return subprocess.CompletedProcess(command, 0, "rustc test\nhost: aarch64-apple-darwin\n", "")
                dep_arg = next((arg for arg in command if arg.startswith("--emit=dep-info=")), None)
                if dep_arg:
                    Path(dep_arg.partition("=")[2].partition("=")[2]).write_text(f"out: {source}\n\n{source}:\n")
                    return subprocess.CompletedProcess(command, 0, "", "")
                output = Path(command[command.index("--out-dir") + 1])
                (output / "work.ll").write_text('target triple = "aarch64-apple-darwin"\ndefine i32 @work() {\n ret i32 1\n}\n')
                (output / "work.s").write_text("work:\n.cfi_startproc\n mov w0, #1\n ret\n.cfi_endproc\n")
                return subprocess.CompletedProcess(command, 0, "", "")

            with patch.object(analyzer.shutil, "which", return_value=str(proxy)), patch.object(
                analyzer, "resolve_cpu_profile", side_effect=lambda c: resolve_cpu_profile("m2_max" if c == "local" else c)
            ), patch.object(analyzer, "_get_cache_root", return_value=root / "cache"), patch.object(
                analyzer.subprocess, "run", side_effect=run
            ), patch.object(analyzer, "demangle_symbols", side_effect=lambda names: dict(zip(names, names))), patch.object(
                analyzer, "run_llvm_mca_on_loop", return_value=analyzer.MCALoopSimulation(available=False)
            ):
                result = analyzer.analyze_source_function(source, "work", cpu="m2_max")
            self.assertTrue(result.available)
            self.assertEqual(result.compile_provenance["compiler_realpath"], str(rustup.resolve()))
            self.assertEqual(result.compile_provenance["kind"], "synthetic_standalone")
            self.assertFalse(result.compile_provenance["production_equivalent"])


class TargetEvidenceTests(unittest.TestCase):
    def test_unsupported_mca_never_impersonates_requested_model(self):
        for returncode in (0, 1):
            with self.subTest(returncode=returncode), patch.object(analyzer, "_find_llvm_tool", return_value="/mock/llvm-mca"), patch.object(
                analyzer.subprocess, "run", return_value=subprocess.CompletedProcess([], returncode, "", "not a recognized processor; ignoring processor")
            ) as run:
                result = analyzer.run_llvm_mca_on_loop(["add x0, x0, #1"], resolve_cpu_profile("m4_pro"))
            self.assertFalse(result.available)
            self.assertEqual(result.effective_mcpu, "")
            self.assertIn("unavailable", result.unavailable_reason)
            self.assertEqual(run.call_count, 1)

    def test_successful_mca_identifies_effective_model(self):
        cpu = resolve_cpu_profile("m2_max")
        text = "Iterations: 50\nTotal Cycles: 200\nIPC: 2.0\nuOps Per Cycle: 2.0\nBlock RThroughput: 3.0\n"
        with patch.object(analyzer, "_find_llvm_tool", return_value="/mock/llvm-mca"), patch.object(
            analyzer.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, text, "")
        ):
            result = analyzer.run_llvm_mca_on_loop(["add x0, x0, #1"], cpu)
        self.assertTrue(result.available)
        self.assertEqual(result.effective_mcpu, cpu.llvm_mcpu)
        self.assertEqual(result.mca_cycles_per_iter, 4.0)
        self.assertEqual(result.selection_method, "provided_region")

    def test_cross_isa_or_same_isa_other_cpu_cannot_rank(self):
        source = profile()
        self.assertTrue(evaluate_cpu_cost(source, "m2_max").ranking_eligible)
        for target in ("intel_kabylake", "m1"):
            with self.subTest(target=target):
                result = evaluate_cpu_cost(source, target, working_set_kb=1152)
                self.assertFalse(result.evidence_available)
                self.assertFalse(result.ranking_eligible)
                self.assertIsNone(result.est_cycles_per_iter)
                self.assertIsNone(result.est_effective_ipc)
                self.assertGreater(result.modeled_random_load_cycles, 0)

    def test_missing_or_substituted_mca_has_no_cycle_winner(self):
        for mca in (analyzer.MCALoopSimulation(available=False), replace(profile().mca, effective_mcpu="apple-m1")):
            with self.subTest(mca=mca):
                result = evaluate_cpu_cost(replace(profile(), mca=mca), "m2_max")
                self.assertTrue(result.evidence_available)
                self.assertFalse(result.ranking_eligible)
                self.assertIsNone(result.est_cycles_per_iter)

    def test_emitted_isa_mismatch_is_unavailable(self):
        ir = 'target triple = "aarch64-apple-darwin"\ndefine i32 @work() {\n ret i32 1\n}\n'
        with patch.object(analyzer, "compile_source_to_ir_and_asm", return_value=(ir, "", [], "clang_O3_aarch64")):
            result = analyzer.analyze_source_function("work.c", "work", cpu="intel_kabylake")
        self.assertFalse(result.available)
        self.assertIn("does not match", result.unavailable_reason)

    def test_provided_artifact_preserves_provenance_without_fake_mca(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / "release-bench"
            artifact.write_bytes(b"artifact identity")
            with patch.object(analyzer, "disassemble_binary_symbol", return_value=("work", ["mov w0, #1", "ret"], "aarch64")):
                result = analyzer.analyze_source_function("work.rs", "work", cpu="m2_max", release_artifact=artifact)
                wrong_isa = analyzer.analyze_source_function("work.rs", "work", cpu="intel_kabylake", release_artifact=artifact)
        self.assertTrue(result.available)
        self.assertGreater(result.asm_total_insns, 0)
        self.assertEqual(result.compile_provenance["kind"], "provided_artifact_disassembly")
        self.assertIsNone(result.compile_provenance["production_equivalent"])
        self.assertFalse(result.mca.available)
        self.assertFalse(evaluate_cpu_cost(result, "m2_max").ranking_eligible)
        self.assertFalse(wrong_isa.available)

    def test_dossier_uses_independent_targets_and_labels_hypotheses(self):
        def analyze(source, function, *, cpu):
            return profile(cpu.cpu_id, 7.0 if cpu.cpu_id == "m2_max" else 19.0)

        with patch("cpu_xray.cost_model.extract_optimization_chunk", side_effect=ValueError("no chunk")), patch(
            "cpu_xray.cost_model.analyze_source_function", side_effect=analyze
        ):
            text = render_synthesis_dossier("work.c", "work", ["m2_max", "intel_kabylake"], include_extracted_chunk=False)
        target_lines = [line for line in text.splitlines() if line.startswith("[m2_max |") or line.startswith("[intel_kabylake |")]
        self.assertIn("est_cyc/iter=7.00", target_lines[0])
        self.assertIn("est_cyc/iter=19.00", target_lines[1])
        self.assertIn("synthetic_standalone", text)
        self.assertIn("ThinLTO", text)
        self.assertIn("not measured cache residency", text)
        self.assertIn("12%", text)
        self.assertIn("calibration is not used", text)
        self.assertIn("not measured hotness", text)
        self.assertNotIn("Hot Loop ASM Preview", text)

    def test_dossier_formats_unknown_amdahl_without_inventing_leverage(self):
        for values, expected in (
            ((None, None, None), ("1.5x=unavailable", "2.0x=unavailable", "ceiling=unavailable")),
            ((1.125, 1.250, 2.0), ("1.5x=1.125x", "2.0x=1.250x", "ceiling=2.00x")),
            ((1.125, None, None), ("1.5x=1.125x", "2.0x=unavailable", "ceiling=unavailable")),
        ):
            entry = dict(zip(
                ("amdahl_speedup_if_1_5x", "amdahl_speedup_if_2_0x", "amdahl_max_ceiling"), values,
            ))
            entry.update(exclusive_pct=50.0, inclusive_pct=75.0)
            with self.subTest(values=values), patch(
                "cpu_xray.cost_model.extract_optimization_chunk", side_effect=ValueError("no chunk")
            ), patch("cpu_xray.cost_model.analyze_source_function", return_value=profile()):
                text = render_synthesis_dossier(
                    "work.c", "work", ["m2_max"], include_extracted_chunk=False, amdahl_entry=entry,
                )
            for snippet in expected:
                self.assertIn(snippet, text)
            if None in values:
                self.assertIn("not established CPU-work shares", text)
            self.assertIn("exclusive sample share=50.0%", text)

    def test_unavailable_dossier_and_unknown_residency_digest(self):
        unavailable = replace(profile("intel_kabylake"), available=False, unavailable_reason="unsupported CPU")
        with patch("cpu_xray.cost_model.extract_optimization_chunk", side_effect=ValueError("no chunk")), patch(
            "cpu_xray.cost_model.analyze_source_function", return_value=unavailable
        ):
            text = render_synthesis_dossier("work.c", "work", ["intel_kabylake"], include_extracted_chunk=False)
            digest = render_compact_turn2_digest("work.c", "work", "intel_kabylake", abba_result={
                "ok": True, "verdict": "UNVERIFIED", "wall_speedup": 1.0, "candidate_median_ms": 1.0,
                "baseline_median_ms": 1.0, "cycle_reduction_ratio": 0.0, "instruction_ratio_cand_over_base": 0.0,
                "baseline_ipc": 0.0, "candidate_ipc": 0.0, "min_pcore_share": None,
            })
        self.assertIn("est_cyc/iter=unavailable (capacity-only)", text)
        self.assertIn("unsupported CPU", text)
        self.assertIn("P-core=unavailable", digest)


class AmbiguousSourceEvidenceTests(unittest.TestCase):
    def test_unique_assembly_does_not_hide_ambiguous_ir(self):
        ir = (
            'target triple = "aarch64-apple-darwin"\n'
            'define i32 @variant_a() {\n ret i32 1\n}\n'
            'define i32 @variant_b() {\n ret i32 2\n}\n'
        )
        asm = "variant_a:\n.cfi_startproc\n mov w0, #1\n ret\n.cfi_endproc\n"
        mapping = {"variant_a": "crate::codec::decode<u8>", "variant_b": "crate::codec::decode<u16>"}
        with patch.object(analyzer, "compile_source_to_ir_and_asm", return_value=(ir, asm, [], "clang_O3_aarch64")), patch.object(
            analyzer, "demangle_symbols", return_value=mapping
        ):
            result = analyzer.analyze_source_function("codec.rs", "decode", cpu="m2_max")
        self.assertFalse(result.available)
        self.assertIn("ambiguous", result.unavailable_reason)


class MachOSymbolEvidenceTests(unittest.TestCase):
    def test_rust_and_cpp_external_symbols_keep_raw_identity(self):
        rust = "__RNvNtCsgOMKxEcnIPe_9lz4r_core2hc11compress_hc"
        cpp = "__ZN5codec6decodeEi"
        demangled = {
            rust[1:]: "lz4r_core::hc::compress_hc",
            cpp[1:]: "codec::decode(int)",
        }

        def cxxfilt(command, *, input, **kwargs):
            output = "\n".join(demangled.get(s, s) for s in input.splitlines()) + "\n"
            return subprocess.CompletedProcess(command, 0, output, "")

        with patch("cpu_xray.hotspot._find_demangler", return_value="/mock/llvm-cxxfilt"), patch(
            "cpu_xray.hotspot.subprocess.run", side_effect=cxxfilt
        ) as mock_run:
            symbols = analyzer.demangle_symbols([rust, cpp, "_ordinary"])
            self.assertEqual(mock_run.call_args[0][0], ["/mock/llvm-cxxfilt", "-n"])
            self.assertEqual(symbols[rust], "lz4r_core::hc::compress_hc")
            self.assertEqual(symbols[cpp], "codec::decode(int)")
            self.assertEqual(symbols["_ordinary"], "_ordinary")
            self.assertEqual(analyzer._select_best_symbol([rust, cpp], "lz4r_core::hc::compress_hc"), rust)
            self.assertEqual(analyzer._select_best_symbol([rust, cpp], "codec::decode"), cpp)

    def test_rustfilt_chains_remaining_cpp_symbols_to_cxxfilt_with_no_strip_underscore(self):
        rust = "_RNvCs123_7kernels13simd_tile_xor"
        cpp_internal = "_ZL4worki"

        def fake_run(command, *, input, **kwargs):
            lines = input.splitlines()
            if command == ["/mock/rustfilt"]:
                out = ["kernels::simd_tile_xor" if s == rust else s for s in lines]
                return subprocess.CompletedProcess(command, 0, "\n".join(out) + "\n", "")
            if command == ["/mock/c++filt", "-n"]:
                out = ["work(int)" if s == cpp_internal else s for s in lines]
                return subprocess.CompletedProcess(command, 0, "\n".join(out) + "\n", "")
            raise AssertionError(f"unexpected command: {command}")

        with patch("cpu_xray.hotspot._find_demangler", return_value="/mock/rustfilt"), patch(
            "cpu_xray.hotspot._find_cxx_demangler", return_value="/mock/c++filt"
        ), patch("cpu_xray.hotspot.subprocess.run", side_effect=fake_run):
            symbols = analyzer.demangle_symbols([rust, cpp_internal, "_plain"])
            self.assertEqual(symbols[rust], "kernels::simd_tile_xor")
            self.assertEqual(symbols[cpp_internal], "work(int)")
            self.assertEqual(symbols["_plain"], "_plain")


if __name__ == "__main__":
    unittest.main()
