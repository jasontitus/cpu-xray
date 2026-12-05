"""Build-aware extraction must not select inactive C code or rewrite the wrong branch."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpu_xray import cli
from cpu_xray.autotuner import require_spliceable_chunk, splice_candidate_into_file_text
from cpu_xray.c_context import CPreprocessingError
from cpu_xray.hotspot import extract_optimization_chunk


@unittest.skipUnless(shutil.which("clang"), "C preprocessing requires clang")
class TestCContextCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.headers = self.root / "header space"
        self.headers.mkdir()
        (self.headers / "helper.h").write_text(
            "#if defined(USE_WIDE) && USE_WIDE\n"
            "static inline int helper(int x) { return x + 17; }\n"
            "#else\nstatic inline int helper(int x) { return x + 3; }\n#endif\n"
        )
        self.source = self.root / "active.c"
        self.source.write_text('#include "helper.h"\nint kernel(int x) { return helper(x); }\n')
        (self.root / "other.c").write_text("int kernel(int x) { return x + 999; }\n")
        compiler = shutil.which("clang")
        assert compiler is not None
        self.compiler = compiler

    def invoke(self, arguments):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            status = cli.main(arguments)
        return status, out.getvalue(), err.getvalue()

    def extract(self, *options):
        status, text, error = self.invoke([
            "extract-chunk", str(self.source), "--function", "kernel", "--json",
            "--cflag=-I" + str(self.headers), *options,
        ])
        self.assertEqual((status, error), (0, ""))
        return json.loads(text)

    def test_explicit_translation_unit_and_define_undefine_select_active_helper(self):
        wide = self.extract("--cflag=-DUSE_WIDE=1")
        narrow = self.extract("--cflag=-DUSE_WIDE=1", "--cflag=-UUSE_WIDE")
        self.assertRegex(wide["assembled_prompt_chunk"], r"x\s*\+\s*17")
        self.assertNotRegex(wide["assembled_prompt_chunk"], r"x\s*\+\s*(3|999)\b")
        self.assertRegex(narrow["assembled_prompt_chunk"], r"x\s*\+\s*3\b")
        self.assertNotRegex(narrow["assembled_prompt_chunk"], r"x\s*\+\s*(17|999)\b")
        self.assertEqual(Path(wide["preprocessing_provenance"]["entry"]), self.source.resolve())

    def test_database_working_directory_and_spaced_include_directory(self):
        database = self.root / "compile_commands.json"
        database.write_text(json.dumps([{
            "directory": str(self.root), "file": "active.c",
            "arguments": [self.compiler, "-I", "header space", "-DUSE_WIDE=1",
                          "-c", "active.c", "-o", "unused.o"],
        }]))
        result = self.extract("--compile-commands", str(database),
                              "--translation-unit", str(self.source))
        self.assertRegex(result["assembled_prompt_chunk"], r"x\s*\+\s*17")
        self.assertFalse((self.root / "unused.o").exists())

    def test_database_target_override_selects_requested_architecture(self):
        self.source.write_text(
            "#ifdef __aarch64__\nint kernel(int x) { return x + 64; }\n"
            "#else\nint kernel(int x) { return x + 86; }\n#endif\n"
        )
        database = self.root / "compile_commands.json"
        database.write_text(json.dumps([{
            "directory": str(self.root), "file": "active.c",
            "arguments": [self.compiler, "--target=x86_64-apple-darwin",
                          "-march=skylake", "-c", "active.c"],
        }]))
        result = self.extract("--compile-commands", str(database), "--cpu", "m2_max")
        self.assertIn("return x + 64", result["function_source"])
        provenance = result["preprocessing_provenance"]
        self.assertIn("--target=x86_64-apple-darwin", provenance["original_flags"])
        self.assertEqual(provenance["requested_target_overrides"]["mcpu"], "apple-m2")
        self.assertFalse(provenance["production_equivalent"])

    def test_unknown_requested_target_never_uses_host(self):
        status, text, error = self.invoke([
            "extract-chunk", str(self.source), "--function", "kernel",
            "--cpu", "not-a-real-cpu", "--json",
        ])
        self.assertEqual(status, 2)
        self.assertEqual(text, "")
        self.assertIn("Unknown CPU", error)

    def test_invalid_build_context_never_becomes_a_successful_dossier(self):
        missing = str(self.root / "missing-commands.json")
        commands = [
            ["extract-chunk", str(self.source), "--json"],
            ["analyze", str(self.source)],
            *[["dossier", "--source", str(self.source), "--phase", phase, "--cpus", "local"]
              for phase in ("turn1", "turn2", "full")],
        ]
        for command in commands:
            with self.subTest(command=command):
                status, text, error = self.invoke([
                    *command, "--function", "kernel", "--compile-commands", missing,
                ])
                self.assertEqual(status, 2)
                self.assertEqual(text, "")
                self.assertIn("Error:", error)

    def test_missing_include_is_an_error_not_raw_source_fallback(self):
        self.source.write_text('#include "missing.h"\nint kernel(int x) { return x; }\n')
        status, text, error = self.invoke([
            "extract-chunk", str(self.source), "--function", "kernel", "--json",
        ])
        self.assertEqual(status, 2)
        self.assertEqual(text, "")
        self.assertIn("missing.h", error)

    def test_verified_original_span_preserves_the_other_conditional_branch(self):
        original = (
            "#ifdef USE_WIDE\nint kernel(int x) { return x + 17; }\n"
            "#else\nint kernel(int x) { return x - 7; }\n#endif\n"
        )
        self.source.write_text(original)
        chunk = extract_optimization_chunk(self.source, "kernel", extra_cflags=["-DUSE_WIDE=1"])
        require_spliceable_chunk(chunk)
        rewritten = splice_candidate_into_file_text(
            original, chunk.start_line, chunk.end_line, "int kernel(int x) { return x + 29; }"
        )
        self.source.write_text(rewritten)
        driver = self.root / "driver.c"
        driver.write_text("int kernel(int);\nint main(void) { return kernel(4) != EXPECTED; }\n")
        for flags, expected in [(["-DUSE_WIDE=1"], 33), (["-UUSE_WIDE"], -3)]:
            executable = self.root / "check"
            subprocess.run([self.compiler, *flags, f"-DEXPECTED={expected}", str(self.source),
                            str(driver), "-o", str(executable)], check=True, capture_output=True)
            subprocess.run([str(executable)], check=True, capture_output=True)

    def test_macro_generated_function_cannot_be_applied_to_unverified_raw_lines(self):
        self.source.write_text(
            "#define DEFINE(name) int name(int x) { return x + 5; }\nDEFINE(kernel)\n"
        )
        chunk = extract_optimization_chunk(self.source, "kernel")
        with self.assertRaises(CPreprocessingError):
            require_spliceable_chunk(chunk)


if __name__ == "__main__":
    unittest.main()
