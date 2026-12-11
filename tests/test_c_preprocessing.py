"""Consumer regressions for compiler-selected definitions and original provenance."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray.c_context import CPreprocessingError, preprocess, resolve_c_context
from cpu_xray.cost_model import render_synthesis_dossier
from cpu_xray.cpu_profiles import resolve_cpu_profile
from cpu_xray.hotspot import extract_optimization_chunk
from cpu_xray.ir_asm_analyzer import MCALoopSimulation, analyze_source_function


@unittest.skipUnless(shutil.which("clang"), "clang required")
class ActiveCExtractionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def source(self, text, name="work.c"):
        path = self.root / name
        path.write_text(text)
        return path

    def test_inactive_helpers_and_nested_body_are_excluded(self):
        source = self.source("""#if MODE == 2
static inline int helper(void) { return 22; }
#else
static inline int helper(void) { return 11; }
#endif
int work(void) {
#if MODE == 2
 return helper() + 200;
#else
 #if defined(ENABLED)
 return helper() + 100;
 #else
 return helper();
 #endif
#endif
}
""")
        chunk = extract_optimization_chunk(source, "work", extra_cflags=["-DMODE=2", "-UMODE", "-DENABLED"])
        self.assertIn("return 11", chunk.inlined_helpers[0]["source"])
        # The assembled chunk embeds a random temporary path; inspect only code.
        self.assertNotIn("return 22", chunk.assembled_prompt_chunk)
        self.assertNotIn("22", chunk.inlined_helpers[0]["source"])
        self.assertIn("helper() + 100", chunk.function_source)
        self.assertNotIn("200", chunk.function_source)
        self.assertEqual(chunk.inlined_helpers[0]["lines"], "4-4")
        self.assertEqual((chunk.start_line, chunk.end_line), (6, 16))
        self.assertTrue(chunk.preprocessing_provenance["spliceable"])
        override = extract_optimization_chunk(source, "work", extra_cflags=["-DMODE=2"])
        self.assertIn("return 22", override.inlined_helpers[0]["source"])

    def test_translation_unit_selects_header_and_full_provenance(self):
        header = self.source("#if CHOICE\nstatic inline int helper(void) { return 7; }\n#else\nstatic inline int helper(void) { return 9; }\n#endif\n", "chosen.h")
        source = self.source('#define CHOICE 1\n#include "chosen.h"\nint work(void) { return helper(); }\n')
        self.source("static inline int helper(void) { return 99; }", "unrelated.h")
        chunk = extract_optimization_chunk(source, "work")
        self.assertEqual(chunk.inlined_helpers[0]["file"], str(header.resolve()))
        self.assertEqual(chunk.inlined_helpers[0]["lines"], "2-2")
        self.assertIn("return 7", chunk.inlined_helpers[0]["source"])
        # The assembled chunk embeds a random temporary path (which can contain "99"); match code only.
        self.assertNotIn("return 99", chunk.assembled_prompt_chunk)
        self.assertNotIn("return 9;", chunk.assembled_prompt_chunk)
        self.assertEqual(extract_optimization_chunk(header, "helper", translation_unit=source).start_line, 2)
        with self.assertRaises(CPreprocessingError):
            extract_optimization_chunk(header, "helper")

    def test_target_context_selects_architecture_branch(self):
        source = self.source("#if defined(__aarch64__)\nint work(void) { return 64; }\n#else\nint work(void) { return 86; }\n#endif\n")
        for cpu, value, line in (("m2_max", 64, 2), ("intel_kabylake", 86, 4)):
            chunk = extract_optimization_chunk(source, "work", cpu=cpu)
            self.assertIn(f"return {value}", chunk.function_source)
            self.assertEqual(chunk.start_line, line)
            self.assertEqual(chunk.preprocessing_provenance["kind"], "synthetic_standalone")
            self.assertIn("compiler-preprocessed", chunk.assembled_prompt_chunk)

    def test_compile_database_uses_build_cwd_and_ordered_flags(self):
        build = self.root / "build dir"
        build.mkdir()
        (build / "include dir").mkdir()
        (build / "include dir" / "value.h").write_text("#define VALUE 33\n")
        source = self.source('#include "value.h"\n#if MODE\nint work(void) { return 1; }\n#else\nint work(void) { return VALUE; }\n#endif\n')
        database = self.root / "compile_commands.json"
        base = {"directory": str(build), "file": "../work.c"}
        for invocation in (
            {"arguments": [shutil.which("clang"), "-I", "include dir", "-DMODE=1", "-UMODE", "-c", "../work.c", "-o", "work.o"]},
            {"command": "clang -I 'include dir' -DMODE=1 -UMODE -c ../work.c -o work.o"},
        ):
            database.write_text(json.dumps([{**base, **invocation}]))
            chunk = extract_optimization_chunk(source, "work", compile_commands=database)
            self.assertIn("return 33", chunk.function_source)
            self.assertEqual(chunk.preprocessing_provenance["cwd"], str(build.resolve()))
            self.assertFalse((build / "work.o").exists())
            override = extract_optimization_chunk(source, "work", compile_commands=database, extra_cflags=["-DMODE=1"])
            self.assertIn("return 1", override.function_source)

    def test_missing_ambiguous_context_and_shell_commands_fail_closed(self):
        source = self.source("int work(void) { return 1; }\n")
        other = self.source("int other(void) { return 2; }\n", "other.c")
        with self.assertRaisesRegex(CPreprocessingError, "ambiguous"):
            extract_optimization_chunk(self.root, "work")
        self.assertIn("return 1", extract_optimization_chunk(self.root, "work", translation_unit=source).function_source)
        database = self.root / "compile_commands.json"
        entry = {"directory": str(self.root), "file": str(source), "arguments": ["clang", "-c", str(source)]}
        for entries, message in (([entry, entry], "ambiguous"), ([], "no entry for work.c")):
            database.write_text(json.dumps(entries))
            with self.assertRaisesRegex(CPreprocessingError, message):
                extract_optimization_chunk(source, "work", compile_commands=database)
        database.write_text(json.dumps([{**entry, "file": str(other)}]))
        with self.assertRaises(CPreprocessingError):
            extract_optimization_chunk(source, "work", compile_commands=database)
        database.write_text(json.dumps([{"directory": str(self.root), "file": str(source), "command": "clang -c work.c; touch injected"}]))
        with self.assertRaisesRegex(CPreprocessingError, "Shell"):
            extract_optimization_chunk(source, "work", compile_commands=database)
        self.assertFalse((self.root / "injected").exists())

    def test_preprocessing_failure_never_returns_raw_definition(self):
        source = self.source('#include "absent.h"\nint work(void) { return 99; }\n')
        with self.assertRaisesRegex(CPreprocessingError, "preprocessing failed"):
            extract_optimization_chunk(source, "work")
        source.write_text('#error selected context is invalid\nint work(void) { return 99; }\n')
        with self.assertRaisesRegex(CPreprocessingError, "selected context"):
            extract_optimization_chunk(source, "work")

    def test_macro_definitions_and_adjacent_declarations_are_not_spliceable(self):
        source = self.source("#define DEFINE(name) int name(void) { return 1; }\nDEFINE(work)\n")
        chunk = extract_optimization_chunk(source, "work")
        self.assertEqual(chunk.start_line, 2)
        self.assertFalse(chunk.preprocessing_provenance["spliceable"])
        source.write_text("int neighbor(void) { return 0; } int work(void) { return 1; }\n")
        self.assertFalse(extract_optimization_chunk(source, "work").preprocessing_provenance["spliceable"])

    def test_cpp_overloads_are_ambiguous_and_c_has_no_rust_constraints(self):
        source = self.source("int work(int n) { return n; }\nint work(long n) { return (int)n; }\n", "work.cpp")
        with self.assertRaisesRegex(CPreprocessingError, "Ambiguous"):
            extract_optimization_chunk(source, "work")
        self.source("#![no_std]\n#![forbid(unsafe_code)]\n", "lib.rs")
        source = self.source("int work(void) { return 1; }\n")
        chunk = extract_optimization_chunk(source, "work")
        self.assertFalse(chunk.no_std)
        self.assertFalse(chunk.forbid_unsafe)
        self.assertNotIn("#![", chunk.assembled_prompt_chunk)

    def test_rust_target_in_mixed_tree_keeps_rust_extraction(self):
        self.source("int native(void) { return 9; }\n")
        self.source("pub fn rust_work() -> u32 { 7 }\n", "lib.rs")
        chunk = extract_optimization_chunk(self.root, "rust_work")
        self.assertEqual(chunk.language, "rust")
        self.assertEqual(chunk.preprocessing_provenance, {})

    def test_virtual_line_directive_does_not_invent_original_source(self):
        source = self.source('#line 90 "nonexistent-original.c"\nint work(void) { return 1; }\n')
        with self.assertRaises(CPreprocessingError):
            extract_optimization_chunk(source, "work")

    def test_retained_active_header_definition_uses_same_context(self):
        header = self.source("#if MODE == 2\nstatic inline int work(int n) { return n + 22; }\n#else\nstatic inline int work(int n) { return n + 11; }\n#endif\n", "active.h")
        source = self.source('#include "active.h"\n')
        chunk = extract_optimization_chunk(header, "work", translation_unit=source, cpu="m2_max", extra_cflags=["-DMODE=2"])
        with patch("cpu_xray.ir_asm_analyzer.run_llvm_mca_on_loop", return_value=MCALoopSimulation(available=False)):
            profile = analyze_source_function(header, "work", translation_unit=source, cpu="m2_max", extra_cflags=["-DMODE=2"])
        self.assertTrue(profile.available, profile.unavailable_reason)
        self.assertEqual(profile.compile_provenance["flags"], chunk.preprocessing_provenance["flags"])
        self.assertEqual(profile.compile_provenance["entry"], chunk.preprocessing_provenance["entry"])
        self.assertIn("return n + 22", chunk.function_source)

    def test_dossier_does_not_share_one_architecture_source_chunk(self):
        source = self.source("#ifdef __aarch64__\nint work(void) { return 64; }\n#else\nint work(void) { return 86; }\n#endif\n")
        with patch("cpu_xray.ir_asm_analyzer.run_llvm_mca_on_loop", return_value=MCALoopSimulation(available=False)):
            dossier = render_synthesis_dossier(source, "work", ["m2_max", "intel_kabylake"])
        arm = dossier.split("--- Active source context [m2_max] ---", 1)[1].split("Compiler evidence", 1)[0]
        x86 = dossier.split("--- Active source context [intel_kabylake] ---", 1)[1]
        self.assertIn("return 64", arm)
        self.assertNotIn("return 86", arm)
        self.assertIn("return 86", x86)
        self.assertNotIn("return 64", x86)

    def test_dossier_rejects_invalid_initial_and_cross_target_contexts(self):
        for text in (
            '#include "missing.h"\nint work(void) { return 1; }\n',
            '#ifdef __x86_64__\n#error invalid second target\n#endif\nint work(void) { return 1; }\n',
        ):
            source = self.source(text)
            with self.subTest(text=text), patch(
                "cpu_xray.ir_asm_analyzer.run_llvm_mca_on_loop",
                return_value=MCALoopSimulation(available=False),
            ), self.assertRaises(CPreprocessingError):
                render_synthesis_dossier(source, "work", ["m2_max", "intel_kabylake"])

    def test_retention_preserves_explicit_and_driver_selected_language(self):
        cpp = "static int work(int n) { int &value = n; return value + 1; }\n"
        c = "static int work(int n) { int class = n; return class + 1; }\n"
        for filename, compiler, flags, trailing_flags, source_text, language in (
            ("work.c", "clang", ["-x", "c++"], [], cpp, "cpp"),
            ("work.cpp", "clang++", ["-x", "c"], [], c, "c"),
            ("work.c", "clang++", [], [], cpp, "cpp"),
            ("work.cpp", "clang", ["-xc++", "-xc"], [], c, "c"),
            ("work.c", "clang", ["-x", "c++"], ["-x", "none"], cpp, "cpp"),
            ("work.cpp", "clang++", ["-x", "c"], ["-xc++"], c, "c"),
            ("work.c", "clang", [], ["-x", "c++"], c, "c"),
        ):
            with self.subTest(filename=filename, compiler=compiler, flags=flags, trailing_flags=trailing_flags):
                source = self.source(source_text, filename)
                database = self.root / "compile_commands.json"
                database.write_text(json.dumps([{
                    "directory": str(self.root), "file": str(source),
                    "arguments": [compiler, "-O3", "-target", "aarch64-apple-darwin",
                                  "-mcpu=apple-m2", *flags, "-c", str(source), *trailing_flags],
                }]))
                chunk = extract_optimization_chunk(source, "work", compile_commands=database, cpu="m2_max")
                with patch("cpu_xray.ir_asm_analyzer.run_llvm_mca_on_loop", return_value=MCALoopSimulation(available=False)):
                    profile = analyze_source_function(source, "work", compile_commands=database, cpu="m2_max")
                self.assertEqual(chunk.language, language)
                self.assertTrue(profile.available, profile.unavailable_reason)
                self.assertEqual(profile.compile_provenance["language"], language)

    def test_compile_database_rejects_missing_and_multiple_inputs(self):
        source = self.source("int work(void) { return 1; }\n")
        other = self.source("int neighbor(void) { return 2; }\n", "other.c")
        database = self.root / "compile_commands.json"
        for inputs in ([], [str(source), str(source)], [str(source), str(other)]):
            with self.subTest(inputs=inputs):
                database.write_text(json.dumps([{
                    "directory": str(self.root), "file": str(source),
                    "arguments": ["clang", "-O3", "-c", *inputs],
                }]))
                with self.assertRaises(CPreprocessingError):
                    extract_optimization_chunk(source, "work", compile_commands=database)

    def test_database_target_is_overridden_for_preprocessing_and_compilation(self):
        source = self.source("#if defined(__aarch64__)\nint work(int n) { return n + 64; }\n#else\nint work(int n) { return n + 86; }\n#endif\n")
        database = self.root / "compile_commands.json"
        original_flags = ["-O3", "-target", "x86_64-apple-darwin", "-march=skylake",
                          "-Xclang", "-target-cpu", "-Xclang", "skylake", "-c", str(source)]
        database.write_text(json.dumps([{"directory": str(self.root), "file": str(source), "arguments": ["clang", *original_flags]}]))
        chunk = extract_optimization_chunk(source, "work", compile_commands=database, cpu="m2_max")
        with patch("cpu_xray.ir_asm_analyzer.run_llvm_mca_on_loop", return_value=MCALoopSimulation(available=False)):
            profile = analyze_source_function(source, "work", compile_commands=database, cpu="m2_max")
        self.assertTrue(profile.available, profile.unavailable_reason)
        self.assertIn("return n + 64", chunk.function_source)
        self.assertEqual(profile.compile_provenance["flags"], chunk.preprocessing_provenance["flags"])
        self.assertEqual(profile.compile_provenance["original_flags"], original_flags)
        self.assertEqual(profile.compile_provenance["requested_target_overrides"], chunk.preprocessing_provenance["requested_target_overrides"])
        self.assertFalse(profile.compile_provenance["production_equivalent"])

    def test_database_without_target_uses_requested_local_cpu_not_driver_default(self):
        env = patch.dict(os.environ, {"CPU_XRAY_CPU_PROFILE": ""})
        env.start()
        self.addCleanup(env.stop)
        source = self.source("int work(int n) { return n + 1; }\n")
        database = self.root / "compile_commands.json"
        database.write_text(json.dumps([{
            "directory": str(self.root), "file": str(source),
            "arguments": ["clang", "-O3", "-c", str(source)],
        }]))
        with patch("cpu_xray.cpu_profiles.detect_local_cpu_id", return_value="m2_max"), patch(
            "cpu_xray.ir_asm_analyzer.run_llvm_mca_on_loop", return_value=MCALoopSimulation(available=False),
        ):
            profile = analyze_source_function(source, "work", compile_commands=database, cpu="local")
        self.assertTrue(profile.available, profile.unavailable_reason)
        self.assertEqual(profile.compile_provenance["requested_target_overrides"]["mcpu"], "apple-m2")
        self.assertIn("-mcpu=apple-m2", profile.compile_provenance["flags"])

    def test_mixed_forwarded_define_is_active_in_extraction_and_codegen(self):
        source = self.source("int work(void) { return MODE; }\n")
        flags = ["-Xpreprocessor", "-D", "-Wp,MODE=2"]
        chunk = extract_optimization_chunk(source, "work", cpu="intel_kabylake", extra_cflags=flags)
        self.assertIn("return 2", chunk.function_source)
        profile = analyze_source_function(source, "work", cpu="intel_kabylake", extra_cflags=flags)
        self.assertTrue(profile.available, profile.unavailable_reason)

    def test_unsupported_isa_macro_cannot_select_wrong_requested_cpu_branch(self):
        source = self.source("#ifdef __AVX512F__\nint work(void) { return 512; }\n#else\nint work(void) { return 256; }\n#endif\n")
        flags = ["-march=skylake-avx512", "-mavx512f"]
        with self.assertRaisesRegex(CPreprocessingError, "ISA feature"):
            extract_optimization_chunk(source, "work", cpu="intel_kabylake", extra_cflags=flags)
        profile = analyze_source_function(source, "work", cpu="intel_kabylake", extra_cflags=flags)
        self.assertFalse(profile.available)
        self.assertIn("ISA feature", profile.unavailable_reason)

    def test_function_target_attribute_mismatch_remains_unavailable(self):
        source = self.source('__attribute__((target("arch=haswell"))) int work(int n) { return n + 1; }\n')
        profile = analyze_source_function(source, "work", cpu="intel_kabylake")
        self.assertFalse(profile.available)
        self.assertIn("does not match", profile.unavailable_reason)
        self.assertFalse(profile.mca.available)

    def test_unsupported_requested_compiler_cpu_does_not_retry_host(self):
        source = self.source("int work(void) { return 1; }\n")
        cpu = replace(resolve_cpu_profile("m2_max"), llvm_mcpu="cpu-xray-nonexistent")
        context = resolve_c_context(source, cpu=cpu)
        with self.assertRaisesRegex(CPreprocessingError, "preprocessing failed"):
            preprocess(context)


if __name__ == "__main__":
    unittest.main()
