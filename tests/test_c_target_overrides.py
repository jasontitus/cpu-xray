"""Requested targets override build selectors without discarding source context."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray.c_context import CPreprocessingError, resolve_c_context
from cpu_xray.cpu_profiles import resolve_cpu_profile


class CTargetOverrideTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "work.c"
        self.source.write_text("int work(void) { return 1; }\n")
        self.database = self.root / "compile_commands.json"
        self.cpu = resolve_cpu_profile("m2_max")
        self.compiler = patch("cpu_xray.c_context.shutil.which", return_value="/mock/clang")
        self.which = self.compiler.start()
        self.addCleanup(self.compiler.stop)
        self.synthetic_compiler = patch("cpu_xray.ir_asm_analyzer._find_llvm_tool", return_value="/mock/clang")
        self.synthetic_compiler.start()
        self.addCleanup(self.synthetic_compiler.stop)

    def resolve(self, flags, *, cpu="m2_max", extra_cflags=None):
        original = [*flags, "-c", str(self.source)]
        self.database.write_text(json.dumps([{
            "directory": str(self.root), "file": str(self.source),
            "arguments": ["clang", *original],
        }]))
        return resolve_c_context(self.source, cpu=cpu, compile_commands=self.database,
                                 extra_cflags=extra_cflags)

    def test_split_and_equals_selectors_are_replaced_with_requested_target(self):
        for flags in (
            ["-target", "x86_64-apple-darwin", "-mcpu", "native", "-march", "x86-64", "-mtune", "native", "-arch", "x86_64"],
            ["--target=x86_64-apple-darwin", "-mcpu=native", "-march=x86-64", "-mtune=native", "-arch=x86_64"],
            ["--target", "x86_64-apple-darwin", "-target=aarch64-linux-gnu", "-m32", "-m64", "-mx32"],
        ):
            with self.subTest(flags=flags):
                context = self.resolve(flags)
                self.assertEqual(context.flags, ["-target", self.cpu.llvm_mtriple, "-mcpu=apple-m2"])
                provenance = context.provenance()
                self.assertEqual(provenance["original_flags"], [*flags, "-c", str(self.source)])
                self.assertEqual(provenance["requested_target_overrides"]["removed_flags"], flags)
                self.assertFalse(provenance["production_equivalent"])

    def test_forwarded_selectors_cannot_override_driver_target(self):
        for flags in (
            ["-Xclang", "-target-cpu", "-Xclang", "apple-m1"],
            ["-Xclang=-target-cpu", "-Xclang=apple-m1"],
            ["-Xclang", "-target-cpu=apple-m1"],
            ["-Xclang", "-triple", "-Xclang", "x86_64-apple-darwin",
             "-Xclang", "-tune-cpu", "-Xclang", "skylake",
             "-Xclang", "-target-feature", "-Xclang", "+avx2",
             "-Xclang", "-target-feature", "-Xclang", "-neon"],
            ["-Xpreprocessor", "-target-cpu", "-Xpreprocessor", "apple-m1"],
            ["-Xarch_arm64", "-mcpu=apple-m1", "-Xarch_x86_64", "-march=skylake"],
            ["-Xarch_arm64=-mcpu=apple-m1"],
        ):
            with self.subTest(flags=flags):
                context = self.resolve(flags)
                self.assertEqual(context.flags, ["-target", self.cpu.llvm_mtriple, "-mcpu=apple-m2"])
                self.assertEqual(context.provenance()["requested_target_overrides"]["removed_flags"], flags)

    def test_interleaved_forwarded_operands_keep_source_and_abi_options_ordered(self):
        retained = ["-O2", "-D", "MODE=1", "-UMODE", "-I", "include space",
                    "-include", "config.h", "-fshort-enums", "-mabi=darwinpcs",
                    "-Xclang", "-fno-builtin", "-Xpreprocessor", "-DMODE=2", "-x", "c++"]
        context = self.resolve([
            "-Xclang", "-target-cpu", *retained[:10], "-Xclang", "apple-m1", *retained[10:],
        ])
        self.assertEqual(context.flags, [*retained, "-target", self.cpu.llvm_mtriple, "-mcpu=apple-m2"])
        self.assertEqual(context.language, "cpp")

    def test_option_values_named_like_targets_are_not_removed(self):
        retained = ["-I", "-arch", "-D", "-mcpu=apple-m1", "-Xpreprocessor", "-D", "-Xpreprocessor", "-march=skylake"]
        context = self.resolve(retained)
        self.assertEqual(context.flags, [*retained, "-target", self.cpu.llvm_mtriple, "-mcpu=apple-m2"])

    def test_extra_flags_cannot_retarget_database_or_synthetic_context(self):
        extras = ["-DCHOICE=2", "-target", "x86_64-linux-gnu", "-march=skylake"]
        for database in (True, False):
            with self.subTest(database=database):
                context = (self.resolve(["-DCHOICE=1"], extra_cflags=extras) if database else
                           resolve_c_context(self.source, cpu="m2_max", extra_cflags=extras))
                self.assertEqual(context.flags[-3:], ["-target", self.cpu.llvm_mtriple, "-mcpu=apple-m2"])
                self.assertIn("-DCHOICE=2", context.flags)
                self.assertNotIn("-march=skylake", context.flags)
                self.assertEqual(context.provenance()["extra_cflags"], extras)

    def test_requested_x86_cpu_replaces_arm_target_without_losing_abi_flags(self):
        context = self.resolve(["-target", "aarch64-apple-darwin", "-mcpu=apple-m1", "-fshort-wchar", "-mno-red-zone"], cpu="intel_kabylake")
        cpu = resolve_cpu_profile("intel_kabylake")
        self.assertEqual(context.flags, ["-fshort-wchar", "-mno-red-zone", "-target", cpu.llvm_mtriple, f"-march={cpu.llvm_mcpu}"])

    def test_missing_target_operands_are_errors_not_host_defaults(self):
        for flags in (
            ["-target"], ["--target="], ["-march="], ["-mcpu", "-O3"],
            ["-Xclang", "-target-cpu"], ["-Xclang=-target-cpu", "-Xclang="],
            ["-Xarch_arm64", "-mcpu="],
        ):
            with self.subTest(flags=flags), self.assertRaises(CPreprocessingError):
                resolve_c_context(self.source, cpu="m2_max", extra_cflags=flags)

    def test_isa_feature_switches_never_survive_requested_cpu_retargeting(self):
        for flag in ("-mavx512f", "-mno-sse2", "-mfma", "-msve-vector-bits=256"):
            with self.subTest(flag=flag), self.assertRaisesRegex(CPreprocessingError, "ISA feature"):
                self.resolve(["-march=skylake-avx512", flag], cpu="intel_kabylake")

    def test_mixed_preprocessor_forwarding_keeps_operands_and_removes_targets(self):
        context = self.resolve(["-Xpreprocessor", "-D", "-Wp,MODE=2,-target-cpu,apple-m1,-U,OLD"])
        self.assertEqual(context.flags, [
            "-Xpreprocessor", "-D", "-Xpreprocessor", "MODE=2",
            "-Xpreprocessor", "-U", "-Xpreprocessor", "OLD",
            "-target", self.cpu.llvm_mtriple, "-mcpu=apple-m2",
        ])

    def test_gnu_compiler_uses_native_target_without_clang_only_option(self):
        self.which.return_value = "/mock/gcc"
        with patch("cpu_xray.c_context.subprocess.run", side_effect=[
            subprocess.CompletedProcess([], 0, "gcc (GCC) 14.2", ""),
            subprocess.CompletedProcess([], 0, "x86_64-linux-gnu\n", ""),
        ]):
            context = self.resolve(["-O2", "-march=haswell"], cpu="intel_kabylake")
        self.assertEqual(context.flags, ["-O2", "-march=skylake"])
        self.assertEqual(context.provenance()["requested_target_overrides"]["triple"], "x86_64-linux-gnu")

    def test_gnu_cross_isa_request_does_not_fall_back_to_native(self):
        self.which.return_value = "/mock/gcc"
        with patch("cpu_xray.c_context.subprocess.run", side_effect=[
            subprocess.CompletedProcess([], 0, "gcc (GCC) 14.2", ""),
            subprocess.CompletedProcess([], 0, "x86_64-linux-gnu\n", ""),
        ]), self.assertRaisesRegex(CPreprocessingError, "cannot select requested ISA"):
            self.resolve(["-O2"], cpu="m2_max")

    def test_clang_installed_as_gcc_still_receives_target_override(self):
        self.which.return_value = "/mock/gcc"
        with patch("cpu_xray.c_context.subprocess.run", return_value=
                   subprocess.CompletedProcess([], 0, "Apple clang version 17", "")):
            context = self.resolve(["-O2"])
        self.assertEqual(context.flags[-3:], ["-target", self.cpu.llvm_mtriple, "-mcpu=apple-m2"])

    def test_unknown_or_incomplete_requested_profile_is_not_a_host_fallback(self):
        for cpu in ("not-a-real-cpu", "", replace(self.cpu, llvm_mcpu=""),
                    replace(self.cpu, llvm_mtriple=""), replace(self.cpu, isa="unknown")):
            with self.subTest(cpu=cpu), self.assertRaises(CPreprocessingError):
                self.resolve([], cpu=cpu)


if __name__ == "__main__":
    unittest.main()
