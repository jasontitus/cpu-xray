"""Read-only Zig extraction must never enter replacement or tuning workflows."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import autotuner, cli, profiler
from cpu_xray.hotspot import extract_optimization_chunk


class ZigAutotuneTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "work.zig"
        # A line-splice of this function would silently delete its neighbor.
        self.original = b"const spare: u8 = 1; pub fn work() u8 { return 1; }\n"
        self.source.write_bytes(self.original)
        self.response = self.root / "response.txt"
        self.response.write_text("```c\nunsigned char work(void) { return 2; }\n```\n")

    def test_nonspliceable_zig_chunk_rejects_whole_line_replacement(self):
        chunk = extract_optimization_chunk(self.source, "work")
        with self.assertRaisesRegex(ValueError, "Unsupported autotuning language `zig`"):
            autotuner.require_spliceable_chunk(chunk)
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_project_and_standalone_evaluation_reject_before_side_effects(self):
        marker = self.root / "project-command-ran"

        def side_effect(*args, **kwargs):
            marker.write_text("unexpected evaluation")
            raise AssertionError("Zig entered candidate evaluation")

        modes = ({}, {"build_cmd": "build", "test_cmd": "test", "project_root": self.root},
                 {"baseline_standalone_file": self.source})
        with patch.object(autotuner, "analyze_source_function", side_effect=side_effect), patch.object(
            autotuner, "_run_project_command", side_effect=side_effect
        ), patch.object(autotuner, "run_differential_micro_fuzz", side_effect=side_effect):
            for options in modes:
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "Unsupported autotuning language `zig`"):
                    autotuner.evaluate_and_sweep_llm_response(
                        self.response.read_text(), source_path=self.source, function_name="work",
                        target_cpus=["m2_max"], **options,
                    )
        self.assertEqual(self.source.read_bytes(), self.original)
        self.assertFalse(marker.exists())

    def test_cli_apply_winner_rejects_even_an_accepted_candidate_without_deleting_neighbor(self):
        accepted = profiler.ABBAResult(
            ok=True, rounds=1, baseline_label="base", candidate_label="candidate",
            baseline_median_ms=100, candidate_median_ms=80, wall_speedup=1.25,
            cycle_reduction_ratio=1.25, instruction_ratio_cand_over_base=0.9,
            baseline_ipc=2, candidate_ipc=2, min_pcore_share=0.95, noise_cv_pct=1,
            verdict="VERIFIED_FASTER", pmu_ok=True, residency_known=True,
            quiet_for_timing=True, fixed_work=True,
        )
        report = autotuner.AutotuneSweepReport(
            ok=True, function_name="work", parsed_variants_count=1, compiling_variants_count=1,
            winning_label="candidate", winning_code="pub fn work() u8 { return 2; }\n",
            parity_passed=True, abba_result=accepted,
        )
        out, err = io.StringIO(), io.StringIO()
        with patch.object(cli, "evaluate_and_sweep_llm_response", return_value=report), redirect_stdout(out), redirect_stderr(err):
            status = cli.main(["autotune", str(self.source), "--function", "work", "--response",
                               str(self.response), "--apply-winner", "--cpus", "m2_max"])
        self.assertEqual(status, 2)
        self.assertIn("Unsupported autotuning language `zig`", err.getvalue())
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.source.read_bytes(), self.original)

    def test_cli_prompt_and_autotune_modes_fail_with_clear_read_only_errors(self):
        commands = [
            ["prompt", str(self.source), "--function", "work", "--cpus", "m2_max"],
            ["prompt", str(self.source), "--function", "work", "--cpus", "m2_max", "--lean"],
            ["autotune", str(self.source), "--function", "work", "--cpus", "m2_max",
             "--response", str(self.response), "--build-cmd", "build", "--test-cmd", "test"],
            ["autotune", str(self.source), "--function", "work", "--cpus", "m2_max",
             "--response", str(self.response), "--baseline-file", str(self.source)],
        ]
        for command in commands:
            with self.subTest(command=command):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    status = cli.main(command)
                self.assertEqual(status, 2)
                self.assertIn("Unsupported autotuning language `zig`", err.getvalue())
                self.assertIn("Source-only analysis", err.getvalue())
                self.assertEqual(out.getvalue(), "")
                self.assertEqual(self.source.read_bytes(), self.original)

    def test_language_helpers_never_fall_back_to_c_for_zig(self):
        for language in ("zig", "Zig"):
            with self.subTest(language=language):
                with self.assertRaisesRegex(ValueError, "Unsupported autotuning language"):
                    autotuner.build_autotune_contract_footer(language)
                for defines in ({}, {"TILE": 64}):
                    with self.assertRaisesRegex(ValueError, "Unsupported autotuning language"):
                        autotuner.apply_const_overrides("pub fn work() void {}", defines, lang=language)
                response = autotuner.parse_llm_optimization_response(self.response.read_text(), default_lang=language)
                self.assertFalse(response.ok)
                self.assertEqual(response.code, "")
                self.assertIn("Unsupported autotuning language", response.error)
        response = autotuner.parse_llm_optimization_response("```zig\npub fn work() void {}\n```\n")
        self.assertFalse(response.ok)
        self.assertEqual(response.code, "")
        self.assertIn("`zig`", response.error)

    def test_supported_language_aliases_keep_constant_specialization(self):
        for language in ("rust", "rs"):
            result = autotuner.apply_const_overrides("const TILE: usize = 1;\n", {"TILE": 4}, lang=language)
            self.assertEqual(result, "const TILE: usize = 4;\n")
        for language in ("c", "cpp", "c++", "cxx"):
            result = autotuner.apply_const_overrides("int work(void) { return TILE; }\n", {"TILE": 4}, lang=language)
            self.assertTrue(result.startswith("#undef TILE\n#define TILE 4\n"))
            parsed = autotuner.parse_llm_optimization_response(f"```{language}\nint work(void) {{ return 4; }}\n```\n")
            self.assertTrue(parsed.ok, parsed.error)
            self.assertEqual(parsed.language, "c" if language == "c" else "cpp")


if __name__ == "__main__":
    unittest.main()
