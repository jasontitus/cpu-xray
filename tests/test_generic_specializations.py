"""Generic source declarations must retain the selected compiled identity."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import cli, ir_asm_analyzer as analyzer
from cpu_xray.autotuner import build_llm_optimization_prompt, evaluate_and_sweep_llm_response
from cpu_xray.cpu_profiles import resolve_cpu_profile
from cpu_xray.hotspot import demangle_symbols, extract_optimization_chunk


RUST_SYMBOLS_AVAILABLE = (
    shutil.which("rustc") and shutil.which("cargo")
    and demangle_symbols(["_RNvC6kernel4work"]).get("_RNvC6kernel4work") == "kernel::work"
)


class GenericSourceTests(unittest.TestCase):
    def test_turbofish_module_hint_is_not_the_generic_argument_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for module, value in (("codec", 17), ("other", 23)):
                (root / f"{module}.rs").write_text(
                    f"pub fn decode<T>() -> u32 {{ {value} }}\n"
                )
            chunk = extract_optimization_chunk(root, "codec::decode::<std::vec::Vec<u8>>")
            self.assertEqual(Path(chunk.file_path).name, "codec.rs")
            self.assertIn("{ 17 }", chunk.function_source)

    def test_missing_v0_demangler_reports_the_prerequisite(self):
        ir = (
            'target triple = "aarch64-apple-darwin"\n'
            'define i32 @_RNvC6kernel4work() {\nentry:\n ret i32 1\n}\n'
        )
        with patch("cpu_xray.hotspot._find_demangler", return_value=None), patch.object(
            analyzer, "compile_source_to_ir_and_asm", return_value=(ir, "", [], "rustc")
        ):
            profile = analyzer.analyze_source_function("kernel.rs", "work", cpu="m2_max")
        self.assertFalse(profile.available)
        self.assertIn("install rustfilt or LLVM llvm-cxxfilt", profile.unavailable_reason)


@unittest.skipUnless(RUST_SYMBOLS_AVAILABLE, "Rust/Cargo and a v0-capable demangler required")
class GenericCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="generic fixture-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name).resolve()
        (cls.root / "src").mkdir()
        (cls.root / "Cargo.toml").write_text(
            '[package]\nname="generic-fixture"\nversion="0.1.0"\nedition="2021"\n'
            '[lib]\nname="explicit_codec"\n'
        )
        (cls.root / "src/lib.rs").write_text(
            'pub mod codec;\n'
            '#[no_mangle]\npub fn entry(input: &[u8]) -> u32 {\n'
            '    codec::decode::<false, true>(input) ^ codec::decode::<true, false>(input)\n}\n'
            '#[no_mangle]\npub fn plain(input: &[u8]) -> usize { input.len() }\n'
            'pub mod absent;\npub mod neighbor;\npub mod inline;\n'
        )
        cls.source = cls.root / "src/codec.rs"
        cls.source.write_text(
            '#[inline(never)]\n'
            'pub fn decode<const CHECK: bool, const MAPPED: bool>(input: &[u8]) -> u32 {\n'
            '    let mut sum = 0u32;\n'
            '    for &byte in input {\n'
            '        sum = sum.wrapping_add(if CHECK { byte as u32 * 7 } else { byte as u32 });\n'
            '        if MAPPED { sum = sum.rotate_left(3); }\n'
            '    }\n'
            '    sum\n}\n'
        )
        (cls.root / "src/absent.rs").write_text('pub fn hot<T>() -> u32 { 7 }\n')
        (cls.root / "src/neighbor.rs").write_text(
            '#[no_mangle]\npub fn hot() -> u32 { 23 }\n'
        )
        (cls.root / "src/inline.rs").write_text(
            'pub mod left {\npub fn same<T>() -> u32 { 7 }\n}\n'
            'pub mod right {\n#[no_mangle]\npub fn same() -> u32 { 31 }\n}\n'
        )
        cls.cpu = resolve_cpu_profile("local")
        cls.provenance = {}
        with patch.object(analyzer, "_get_cache_root", return_value=cls.root / "cache"):
            cls.compiled = analyzer.compile_source_to_ir_and_asm(
                cls.source, cpu=cls.cpu, provenance=cls.provenance,
            )
        cls.identities = (
            "explicit_codec::codec::decode::<false, true>",
            "explicit_codec::codec::decode::<true, false>",
        )

    def setUp(self):
        self.compiler = patch.object(analyzer, "compile_source_to_ir_and_asm", return_value=self.compiled)
        self.compiler.start()
        self.addCleanup(self.compiler.stop)
        self.mca = patch.object(analyzer, "run_llvm_mca_on_loop", return_value=analyzer.MCALoopSimulation(
            available=False, unavailable_reason="Simulator outside symbol-selection test scope",
        ))
        self.mca.start()
        self.addCleanup(self.mca.stop)

    def invoke(self, args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = cli.main(args)
        self.assertEqual(err.getvalue(), "")
        return status, out.getvalue()

    def test_ambiguous_request_reports_actual_specializations_without_ranking(self):
        status, output = self.invoke([
            "analyze", str(self.source), "--function", "decode", "--cpu", self.cpu.cpu_id,
        ])
        report = json.loads(output)
        self.assertEqual(status, 2)
        self.assertFalse(report["ranking_eligible"])
        self.assertIsNone(report["est_cycles_per_iter"])
        selection = report["static_profile"]["compile_provenance"]["function_selection"]
        self.assertIsNone(selection["selected_symbol"])
        self.assertEqual({item["demangled"] for item in selection["candidates"]}, set(self.identities))
        for identity in self.identities:
            self.assertIn(identity, report["unavailable_reason"])

    def test_exact_const_specializations_select_distinct_real_ir_and_assembly(self):
        selected = []
        for identity in self.identities:
            profile = analyzer.analyze_source_function(self.source, identity, cpu=self.cpu)
            self.assertTrue(profile.available, profile.unavailable_reason)
            self.assertGreater(profile.num_basic_blocks, 0)
            self.assertGreater(profile.asm_total_insns, 0)
            selection = profile.compile_provenance["function_selection"]
            self.assertEqual(selection["candidates"][0]["demangled"], identity)
            self.assertEqual(selection["selected_symbol"], profile.matched_symbol)
            selected.append(profile.matched_symbol)
        self.assertNotEqual(*selected)
        self.assertEqual(self.provenance["crate_name"], "explicit_codec")
        self.assertFalse(self.provenance["production_equivalent"])
        self.assertIn(str(self.root / "Cargo.toml"), self.provenance["dependency_paths"])

    def test_wrong_const_arguments_or_module_never_select_a_neighbor(self):
        for identity in (
            "explicit_codec::codec::decode::<false, false>",
            "explicit_codec::other::decode::<false, true>",
        ):
            with self.subTest(identity=identity):
                profile = analyzer.analyze_source_function(self.source, identity, cpu=self.cpu)
                self.assertFalse(profile.available)
                self.assertEqual(profile.matched_symbol, "")
                self.assertEqual(profile.compile_provenance["function_selection"]["candidates"], [])

    def test_dossier_phases_and_prompt_keep_selected_specialization(self):
        identity = self.identities[0]
        for phase in ("full", "turn2"):
            with self.subTest(phase=phase):
                status, output = self.invoke([
                    "dossier", "--phase", phase, "--source", str(self.source),
                    "--function", identity, "--cpus", self.cpu.cpu_id,
                ])
                self.assertEqual(status, 0)
                self.assertIn("available=True", output)
                self.assertIn("Selected compiler identity: " + identity, output)
                self.assertNotIn("identity is ambiguous", output)
        prompt = build_llm_optimization_prompt(self.source, identity, target_cpus=[self.cpu.cpu_id])
        self.assertIn("Selected compiler identity: " + identity, prompt)
        self.assertIn("pub fn decode<const CHECK: bool", prompt)

    def test_sweep_retains_specialization_without_promoting_unverified_code(self):
        report = evaluate_and_sweep_llm_response(
            "```rust\n" + self.source.read_text() + "\n```",
            source_path=self.source, function_name=self.identities[0],
            target_cpus=[self.cpu.cpu_id], project_root=self.root,
        )
        self.assertEqual(report.compiling_variants_count, 1)
        self.assertTrue(report.variants[0].per_cpu_cost[self.cpu.cpu_id]["available"])
        self.assertIsNone(report.winning_label)
        self.assertEqual(report.winning_code, "")

    def test_source_location_still_selects_the_non_generic_declaration(self):
        entry = self.root / "src/lib.rs"
        selector = f"{entry}:7"
        status, output = self.invoke([
            "analyze", str(entry), "--function", selector, "--cpu", self.cpu.cpu_id,
        ])
        report = json.loads(output)
        self.assertTrue(report["static_profile"]["available"], output)
        self.assertEqual(report["static_profile"]["compile_provenance"]["function_selection"]["requested"], "plain")
        self.assertEqual(status, 2)  # No simulator evidence is supplied in this test.

    def test_source_location_cannot_select_an_emitted_neighbor(self):
        absent = self.root / "src/absent.rs"
        status, output = self.invoke([
            "analyze", str(absent), "--function", f"{absent}:1", "--cpu", self.cpu.cpu_id,
        ])
        report = json.loads(output)
        self.assertEqual(status, 2)
        self.assertFalse(report["static_profile"]["available"])
        self.assertEqual(report["static_profile"]["matched_symbol"], "")
        self.assertEqual(report["static_profile"]["compile_provenance"]["function_selection"]["candidates"], [])
        neighbor = self.root / "src/neighbor.rs"
        profile = analyzer.analyze_source_function(neighbor, f"{neighbor}:2", cpu=self.cpu)
        self.assertTrue(profile.available, profile.unavailable_reason)
        self.assertEqual(profile.matched_symbol, "hot")
        inline = self.root / "src/inline.rs"
        missing = analyzer.analyze_source_function(inline, f"{inline}:2", cpu=self.cpu)
        present = analyzer.analyze_source_function(inline, f"{inline}:6", cpu=self.cpu)
        self.assertFalse(missing.available)
        self.assertEqual(missing.matched_symbol, "")
        self.assertTrue(present.available, present.unavailable_reason)
        self.assertEqual(present.matched_symbol, "same")

    def test_source_location_keeps_generic_ambiguity(self):
        profile = analyzer.analyze_source_function(self.source, f"{self.source}:2", cpu=self.cpu)
        self.assertFalse(profile.available)
        self.assertEqual(
            {item["demangled"] for item in profile.compile_provenance["function_selection"]["candidates"]},
            set(self.identities),
        )

    def test_missing_debug_metadata_cannot_bypass_source_constraint(self):
        ir, asm, remarks, backend = self.compiled
        ir = re.sub(r"!dbg !\d+", "", ir)
        with patch.object(analyzer, "compile_source_to_ir_and_asm", return_value=(ir, asm, remarks, backend)):
            entry = self.root / "src/lib.rs"
            profile = analyzer.analyze_source_function(entry, f"{entry}:7", cpu=self.cpu)
        self.assertFalse(profile.available)
        self.assertEqual(profile.matched_symbol, "")


@unittest.skipUnless(RUST_SYMBOLS_AVAILABLE, "Rust/Cargo and a v0-capable demangler required")
class GenericIdentityEdgeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="generic review-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.cpu = resolve_cpu_profile("local")
        cache_directory = tempfile.TemporaryDirectory(prefix="generic cache-")
        self.addCleanup(cache_directory.cleanup)
        cache = patch.object(analyzer, "_get_cache_root", return_value=Path(cache_directory.name))
        cache.start()
        self.addCleanup(cache.stop)
        mca = patch.object(analyzer, "run_llvm_mca_on_loop", return_value=analyzer.MCALoopSimulation(available=False))
        mca.start()
        self.addCleanup(mca.stop)

    def make_package(self, lib_path="src/lib.rs"):
        (self.root / "Cargo.toml").write_text(
            '[package]\nname="identity-fixture"\nversion="0.1.0"\nedition="2021"\n'
            f'[lib]\nname="explicit_codec"\npath="{lib_path}"\n'
        )
        entry = self.root / lib_path
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text('pub fn work() -> u32 { 1 }\n')
        return entry

    def test_standalone_file_beside_manifest_is_not_a_cargo_target(self):
        self.make_package()
        scratch = self.root / "scratch.rs"
        scratch.write_text('pub fn work() -> u32 { 2 }\n')
        profile = analyzer.analyze_source_function(scratch, "scratch::work", cpu=self.cpu)
        self.assertTrue(profile.available, profile.unavailable_reason)
        self.assertNotIn("cargo_manifest", profile.compile_provenance)

    def test_deep_custom_target_keeps_cargo_name(self):
        entry = self.make_package("nested/deep/code/entry.rs")
        profile = analyzer.analyze_source_function(entry, "explicit_codec::work", cpu=self.cpu)
        self.assertTrue(profile.available, profile.unavailable_reason)
        self.assertEqual(profile.compile_provenance["crate_name"], "explicit_codec")

    def test_symlinked_crate_root_matches_cargo_identity(self):
        entry = self.make_package()
        implementation = self.root / "implementation.rs"
        implementation.write_text('pub mod codec;\n')
        entry.unlink()
        entry.symlink_to(implementation)
        module = entry.parent / "codec.rs"
        module.write_text('pub fn work() -> u32 { 3 }\n')
        profile = analyzer.analyze_source_function(module, "explicit_codec::codec::work", cpu=self.cpu)
        self.assertTrue(profile.available, profile.unavailable_reason)
        self.assertEqual(profile.compile_provenance["crate_name"], "explicit_codec")

    def test_qualified_standalone_candidate_keeps_the_requested_declaration(self):
        source = self.root / "kernel.rs"
        code = 'pub fn reduce(input: &[u8]) -> u64 { input.iter().map(|&b| b as u64).sum() }\n'
        source.write_text(code)
        report = evaluate_and_sweep_llm_response(
            "```rust\nconst PAD: u32 = 0;\n" + code + "\n```",
            source_path=source, function_name="kernel::reduce",
            target_cpus=[self.cpu.cpu_id], baseline_standalone_file=source,
        )
        self.assertEqual(report.compiling_variants_count, 1, report.variants[0].compile_error)
        self.assertTrue(report.variants[0].per_cpu_cost[self.cpu.cpu_id]["available"])
        self.assertIsNone(report.winning_label)

    def test_copied_file_location_tracks_a_shifted_replacement(self):
        entry = self.make_package()
        code = 'const PAD: u32 = 7;\npub fn work() -> u32 { PAD }\n'
        report = evaluate_and_sweep_llm_response(
            "```rust\n" + code + "\n```", source_path=entry,
            function_name=f"{entry}:1", target_cpus=[self.cpu.cpu_id], project_root=self.root,
        )
        self.assertEqual(report.compiling_variants_count, 1, report.variants[0].compile_error)
        self.assertTrue(report.variants[0].per_cpu_cost[self.cpu.cpu_id]["available"])
        self.assertIsNone(report.winning_label)

    def test_standalone_relocation_does_not_erase_const_arguments(self):
        source = self.root / "kernel.rs"
        code = (
            '#[inline(never)]\npub fn work<const CHECK: bool>(input: &[u8]) -> u64 {\n'
            'input.iter().map(|&b| if CHECK { b as u64 } else { 0 }).sum()\n}\n'
            'pub fn entry(input: &[u8]) -> u64 { work::<true>(input) }\n'
        )
        source.write_text(code)
        for argument, available in (("true", True), ("false", False)):
            with self.subTest(argument=argument):
                report = evaluate_and_sweep_llm_response(
                    "```rust\n" + code + "\n```", source_path=source,
                    function_name=f"kernel::work::<{argument}>",
                    target_cpus=[self.cpu.cpu_id], baseline_standalone_file=source,
                )
                self.assertEqual(report.compiling_variants_count, int(available))
                self.assertEqual(report.variants[0].per_cpu_cost[self.cpu.cpu_id]["available"], available)
                self.assertIsNone(report.winning_label)
