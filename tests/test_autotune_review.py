"""Consumer regressions for isolated evaluation and guarded winner application."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray import autotuner, cli, diff_tester, profiler, source_edit
from cpu_xray.project_copy import ProjectCopy


def accepted_evidence():
    return profiler.ABBAResult(
        ok=True, rounds=6, hardware_gate={"passed": True}, controls=[{}, {}], baseline_label="baseline", candidate_label="candidate",
        baseline_median_ms=100, candidate_median_ms=80, wall_speedup=1.25,
        cycle_reduction_ratio=1.25, instruction_ratio_cand_over_base=0.9,
        baseline_ipc=2, candidate_ipc=2, min_pcore_share=0.95, noise_cv_pct=1,
        verdict="VERIFIED_FASTER", pmu_ok=True, residency_known=True,
        quiet_for_timing=True, fixed_work=True,
    )


class TestIsolatedSweep(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.project = self.root / "workspace"
        self.project.mkdir()
        self.source = self.project / "lib.rs"
        self.original = "pub fn transform() {}\n"
        self.source.write_text(self.original)
        self.chunk = SimpleNamespace(language="rust", forbid_unsafe=False, table_footprints={},
                                     target_function="transform",
                                     file_path=str(self.source), start_line=1, end_line=1)
        self.stack.enter_context(patch.object(autotuner, "extract_optimization_chunk", return_value=self.chunk))
        self.analyze = self.stack.enter_context(patch.object(autotuner, "analyze_source_function", return_value=SimpleNamespace(
            available=True, unavailable_reason=None, num_loops=1, max_simd_bits=128,
            loop_max_simd_bits=0, loop_bounds_check_edges=0)))
        self.stack.enter_context(patch.object(autotuner, "evaluate_cpu_cost", side_effect=lambda profile, cpu, **kw: SimpleNamespace(
            ranking_eligible=profile.available, est_cycles_per_iter=10 if profile.available else None,
            primary_regime="TEST", cache_residency_tier="L1", static_profile=profile)))
        self.response = ('```rust\nconst TILE: usize = 1;\npub fn transform() {}\n```\n'
                         '```tuning\n[{"label":"second","defines":{"TILE":2}}]\n```')

    def sweep(self, **kwargs):
        return autotuner.evaluate_and_sweep_llm_response(
            self.response, source_path=self.source, function_name="transform", target_cpus=["m2_max"],
            project_root=self.project, **kwargs)

    def test_real_project_context_survives_synthetic_compile_failure_and_relocates_benchmarks(self):
        dependency = self.root / "dependency"
        dependency.mkdir()
        (dependency / "Cargo.toml").write_text('[package]\nname="dependency"\nversion="0.1.0"\n')
        (dependency / "value.rs").write_text("pub const VALUE: usize = 7;\n")
        (self.project / "Cargo.toml").write_text('[dependencies]\ndependency={path="../dependency"}\n')
        self.source.write_text('#[path="../dependency/value.rs"]\nmod value;\n' + self.original)
        self.original = self.source.read_text()
        self.chunk.start_line = self.chunk.end_line = 3
        self.analyze.side_effect = RuntimeError("standalone compiler cannot resolve dependency")
        baseline = self.project / "baseline"
        candidate = self.project / "candidate"
        baseline.write_text("frozen baseline")
        candidate.write_text("old candidate")
        runs = []

        def run(argv, *, cwd, **kwargs):
            copied = Path(cwd)
            self.assertNotEqual(copied, self.project)
            self.assertEqual(self.source.read_text(), self.original)
            self.assertEqual((copied.parent / "dependency/value.rs").read_text(), "pub const VALUE: usize = 7;\n")
            self.assertIn("const TILE", (copied / "lib.rs").read_text())
            self.assertEqual(argv[1], str(copied / "Cargo.toml"))
            (copied / "candidate").write_text("built candidate")
            runs.append(copied)
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def abba(base, cand, *, cwd, **kwargs):
            self.assertNotEqual(base[0], str(baseline))
            self.assertEqual(cand[0], str(Path(cwd) / "candidate"))
            self.assertEqual(Path(cand[0]).read_text(), "built candidate")
            self.assertEqual(Path(base[0]).read_text(), "frozen baseline")
            return accepted_evidence()

        with patch.object(autotuner, "_run_project_command", side_effect=run), patch.object(autotuner, "run_abba_comparison", side_effect=abba):
            result = self.sweep(build_cmd=f'build "{self.project / "Cargo.toml"}"',
                                test_cmd=f'test "{self.project / "Cargo.toml"}"',
                                baseline_bench_cmd="./baseline", candidate_bench_cmd=str(candidate), fixed_work=True)
        self.assertEqual(result.compiling_variants_count, 2)
        self.assertEqual(result.static_best_by_cpu, {})
        self.assertTrue(result.parity_passed)
        self.assertIsNotNone(result.winning_label)
        self.assertEqual(candidate.read_text(), "old candidate")
        self.assertEqual(self.source.read_text(), self.original)
        self.assertTrue(all(not path.exists() for path in runs))

    def test_interrupted_build_never_writes_original(self):
        def interrupt(*args, **kwargs):
            self.assertEqual(self.source.read_text(), self.original)
            self.source.write_text("concurrent user edit\n")
            raise KeyboardInterrupt()
        with patch.object(autotuner, "_run_project_command", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            self.sweep(build_cmd="build")
        self.assertEqual(self.source.read_text(), "concurrent user edit\n")

    def test_hanging_standalone_candidate_does_not_abort_later_winner(self):
        passed = diff_tester.DiffTestVerdict(ok=True, parity_passed=True, bug_category="NONE",
                                           diagnostic_summary="verified", abba_result=accepted_evidence())
        with patch.object(autotuner, "run_differential_micro_fuzz", side_effect=[subprocess.TimeoutExpired("candidate", 1), passed]):
            result = self.sweep(baseline_standalone_file=self.source, output_capacity=4096)
        self.assertEqual(result.variants[0].bug_category, "TIMEOUT")
        self.assertEqual(result.winning_label, "second")
        self.assertIn("TILE: usize = 2", result.winning_code)

    def test_offline_confirmation_rebuilds_only_stronger_lower_bound_and_tracks_original(self):
        self.chunk.assembled_prompt_chunk = self.original
        reply = self.root / "reply.md"
        reply.write_text(self.response)
        vault = self.root / "vault.jsonl"
        runs = []

        def compare(base, candidate, **kwargs):
            runs.append(candidate.read_text())
            result = accepted_evidence()
            point, floor = [(3, 1.01), (2, 1.4), (1.8, 1.2)][len(runs) - 1]
            result.cycle_reduction_ratio = result.wall_speedup = point
            result.hardware_gate.update(
                cycles={"lower": 1.3, "ratio": point, "upper": 4},
                wall={"lower": floor, "ratio": point, "upper": 4})
            return diff_tester.DiffTestVerdict(ok=True, parity_passed=True, bug_category="NONE",
                                              diagnostic_summary="verified", abba_result=result)

        with patch.object(cli, "extract_optimization_chunk", return_value=self.chunk), \
                patch.object(autotuner, "run_differential_micro_fuzz", side_effect=compare), \
                patch.object(autotuner, "detect_local_cpu_id", return_value="amd_zen4"), \
                redirect_stdout(io.StringIO()) as buf:
            rc = cli.main(["autotune", str(self.source), "--function", "transform", "--robust",
                           "--response", str(reply), "--baseline-file", str(self.source),
                           "--cpus", "m2_max", "--apply-winner", "--emit-xray-trace", str(vault)])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["confirmation"]["selected_label"], "second")
        self.assertEqual(report["screen"]["second"]["min_paired_lower_bound"], 1.3)
        self.assertEqual(report["screen"]["default"]["min_paired_lower_bound"], 1.01)
        self.assertEqual(len(runs), 3)
        self.assertIn("TILE: usize = 2", runs[1])
        self.assertEqual(runs[2], runs[1])
        self.assertEqual(self.source.read_text(), runs[2])
        saved = json.loads(vault.read_text())
        self.assertEqual(saved["hardware_id"], "amd_zen4")
        self.assertEqual(saved["baseline_code"], self.original)
        self.assertEqual(saved["speedup_x"], 1.8)

    def test_control_failure_is_distinct_from_a_wrong_answer(self):
        timing = accepted_evidence()
        timing.ok = False
        timing.verdict = "CONTROL_FAILED"
        timing.warnings = ["no counters"]
        blocked = diff_tester.DiffTestVerdict(ok=False, parity_passed=True, bug_category="BENCHMARK_CONTROL_FAILED",
                                            diagnostic_summary="no counters", abba_result=timing)
        with patch.object(autotuner, "run_differential_micro_fuzz", return_value=blocked):
            report = self.sweep(baseline_standalone_file=self.source, conservative=True)
        self.assertFalse(report.winning_code)
        self.assertTrue(report.screen["default"]["output_parity"])
        self.assertIsNone(report.screen["default"]["min_paired_lower_bound"])
        self.assertEqual(report.screen["default"]["warnings"], ["no counters"])

    def test_synthetic_timeout_does_not_block_project_tests(self):
        self.analyze.side_effect = subprocess.TimeoutExpired("rustc", 1)
        with patch.object(autotuner, "_run_project_command", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")):
            result = self.sweep(test_cmd="test")
        self.assertEqual(result.compiling_variants_count, 2)
        self.assertTrue(result.parity_passed)
        self.assertIsNone(result.winning_label)
        self.assertEqual(result.winning_code, "")

    def test_enclosing_workspace_and_parent_relative_source_are_copied(self):
        (self.project / "Cargo.toml").write_text('[workspace]\nmembers=["member"]\n')
        member = self.project / "member"
        member.mkdir()
        (member / "lib.rs").write_text('#[path="../shared.rs"] mod shared;\n')
        (self.project / "shared.rs").write_text("pub const VALUE: usize = 1;\n")
        with tempfile.TemporaryDirectory() as td:
            copy = ProjectCopy(member, Path(td))
            self.assertEqual((copy.cwd.parent / "shared.rs").read_text(), "pub const VALUE: usize = 1;\n")
            self.assertTrue((copy.cwd.parent / "Cargo.toml").is_file())

    def test_symlinked_module_uses_same_candidate_as_project_build(self):
        shared = self.root / "shared"
        shared.mkdir()
        actual = shared / "target.rs"
        actual.write_text("baseline\n")
        alias = self.project / "alias.rs"
        alias.symlink_to(actual)
        with tempfile.TemporaryDirectory() as td:
            copy = ProjectCopy(self.project, Path(td))
            copied_target = copy.path(actual)
            copied_target.write_text("candidate\n")
            self.assertTrue((copy.cwd / "alias.rs").is_symlink())
            self.assertEqual((copy.cwd / "alias.rs").read_text(), "candidate\n")
            self.assertEqual(actual.read_text(), "baseline\n")

    def test_candidate_benchmark_cannot_fall_back_to_original_or_external_binary(self):
        external = self.root / "external"
        external.write_text("not the candidate")
        with tempfile.TemporaryDirectory() as td:
            copy = ProjectCopy(self.project, Path(td))
            for command in ([str(external)], ["missing-candidate"]):
                with self.subTest(command=command), self.assertRaisesRegex(ValueError, "project copy"):
                    copy.candidate_command(command)

    def test_existing_candidate_cannot_satisfy_a_noop_build(self):
        (self.project / "baseline").write_text("baseline")
        (self.project / "candidate").write_text("stale executable")
        with patch.object(autotuner, "_run_project_command", return_value=SimpleNamespace(
            returncode=0, stdout="", stderr="")), patch.object(autotuner, "run_abba_comparison") as abba:
            result = self.sweep(build_cmd="build", test_cmd="test", baseline_bench_cmd="./baseline",
                                candidate_bench_cmd="./candidate", fixed_work=True)
        self.assertEqual(result.compiling_variants_count, 0)
        self.assertIsNone(result.winning_label)
        self.assertTrue(all(variant.bug_category == "BUILD_FAILED" for variant in result.variants))
        self.assertEqual((self.project / "candidate").read_text(), "stale executable")
        abba.assert_not_called()

    def test_test_rebuild_cannot_replace_the_measured_candidate(self):
        (self.project / "baseline").write_text("baseline")
        def command(argv, *, cwd, **kwargs):
            (Path(cwd) / "candidate").write_text("release" if argv[0] == "build" else "test configuration")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(autotuner, "_run_project_command", side_effect=command), patch.object(
            autotuner, "run_abba_comparison") as abba:
            result = self.sweep(build_cmd="build", test_cmd="test", baseline_bench_cmd="./baseline",
                                candidate_bench_cmd="./candidate", fixed_work=True)
        self.assertIsNone(result.winning_label)
        self.assertTrue(all(variant.bug_category == "BENCHMARK_FAILED" for variant in result.variants))
        abba.assert_not_called()

    def test_dependency_change_between_variants_invalidates_evidence(self):
        dependency = self.project / "dependency.rs"
        dependency.write_text("pub const VALUE: usize = 1;\n")
        def command(*args, **kwargs):
            dependency.write_text("pub const VALUE: usize = 2;\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(autotuner, "_run_project_command", side_effect=command), self.assertRaisesRegex(ValueError, "changed"):
            self.sweep(test_cmd="test")

    def test_expected_application_source_is_also_the_evaluated_source(self):
        with self.assertRaisesRegex(ValueError, "changed before candidate evaluation"):
            self.sweep(expected_source=(self.source, b"previous contents\n"))

    def test_splicing_keeps_absolute_dependencies_inside_copy(self):
        dependency = self.root / "dependency.rs"
        dependency.write_text("pub const VALUE: usize = 1;\n")
        self.source.write_text(f'const LABEL: &str = "{dependency}";\n#[path="{dependency}"] mod dependency;\n{self.original}')
        self.chunk.start_line = self.chunk.end_line = 3
        def command(argv, *, cwd, **kwargs):
            copied_source = (Path(cwd) / "lib.rs").read_text()
            self.assertNotIn(f'path="{dependency}"', copied_source)
            self.assertIn("const TILE", copied_source)
            self.assertIn(str(Path(cwd).parent / "dependency.rs"), copied_source)
            self.assertIn(f'const LABEL: &str = "{dependency}";', copied_source)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(autotuner, "_run_project_command", side_effect=command):
            self.assertTrue(self.sweep(test_cmd="test").parity_passed)

    def test_cargo_environment_and_config_outputs_are_relocated(self):
        config = self.project / ".cargo" / "config.toml"
        config.parent.mkdir()
        configured = self.root / "configured-target"
        config.write_text(f'[build]\ntarget-dir = "{configured}"\n')
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {}, clear=True):
            copy = ProjectCopy(self.project, Path(td))
            self.assertEqual(copy.environment()["CARGO_TARGET_DIR"], str(copy.path(configured)))
            self.assertNotIn(f'"{configured}"', copy.path(config).read_text())
            external = self.root / "external-target"
            with patch.dict(os.environ, {"CARGO_TARGET_DIR": str(external)}):
                self.assertEqual(copy.environment()["CARGO_TARGET_DIR"], str(copy.path(external)))
                self.assertEqual(copy.candidate_command([str(external / "bench")], require_built=False)[0],
                                 str(copy.path(external / "bench")))

    def test_parent_dependency_does_not_overwrite_already_relocated_links(self):
        actual = self.root / "shared.rs"
        actual.write_text("value")
        (self.project / "alias.rs").symlink_to(actual)
        (self.project / "Cargo.toml").write_text('[dependencies]\nparent={path=".."}\n')
        with tempfile.TemporaryDirectory() as td:
            copy = ProjectCopy(self.project, Path(td))
            self.assertEqual((copy.cwd / "alias.rs").read_text(), "value")
            self.assertEqual((copy.cwd / "alias.rs").resolve(), copy.path(actual))

    def test_crlf_evaluation_matches_scope_preserving_application(self):
        self.source.write_bytes(b"// keep\r\npub fn transform() {}\r\n// eof")
        self.chunk.start_line = self.chunk.end_line = 2
        def command(argv, *, cwd, **kwargs):
            candidate = (Path(cwd) / "lib.rs").read_bytes()
            self.assertEqual(candidate, b"// keep\r\nconst TILE: usize = 1;\r\npub fn transform() {}\r\n// eof")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        self.response = self.response.split("```tuning")[0]
        with patch.object(autotuner, "_run_project_command", side_effect=command):
            self.assertTrue(self.sweep(test_cmd="test").parity_passed)

    def test_baseline_is_frozen_when_build_and_baseline_paths_overlap(self):
        executable = self.project / "bench"
        executable.write_text("baseline")
        def command(argv, *, cwd, **kwargs):
            if argv[0] == "build":
                executable.write_text("unrelated concurrent rebuild")
                (Path(cwd) / "bench").write_text("candidate")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        def abba(base, candidate, **kwargs):
            self.assertEqual(Path(base[0]).read_text(), "baseline")
            self.assertEqual(Path(candidate[0]).read_text(), "candidate")
            self.assertNotEqual(base[0], candidate[0])
            return accepted_evidence()
        with patch.object(autotuner, "_run_project_command", side_effect=command), patch.object(
            autotuner, "run_abba_comparison", side_effect=abba):
            self.assertIsNotNone(self.sweep(build_cmd="build", test_cmd="test",
                baseline_bench_cmd="./bench", candidate_bench_cmd="./bench", fixed_work=True).winning_label)

    def test_nested_workspace_does_not_inherit_an_outer_workspace(self):
        (self.root / "Cargo.toml").write_text('[workspace]\nmembers=["workspace"]\n')
        (self.project / "Cargo.toml").write_text('[workspace]\nmembers=[]\n')
        with tempfile.TemporaryDirectory() as td:
            copy = ProjectCopy(self.project, Path(td))
            self.assertFalse((copy.cwd.parent / "Cargo.toml").exists())

    def test_added_source_input_invalidates_an_earlier_candidate(self):
        def command(*args, **kwargs):
            (self.project / "new.rs").write_text("pub const VALUE: usize = 3;\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch.object(autotuner, "_run_project_command", side_effect=command), self.assertRaisesRegex(ValueError, "changed"):
            self.sweep(test_cmd="test")

    def test_cached_objects_and_cmake_build_directories_are_not_reused(self):
        (self.project / "old.o").write_bytes(b"stale object")
        (self.project / "old.a").write_bytes(b"stale archive")
        build = self.project / "build"
        build.mkdir()
        (build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={self.project}\n")
        (build / "Makefile").write_text(f"all:\n\tmake -C {self.project}\n")
        with tempfile.TemporaryDirectory() as td:
            copy = ProjectCopy(self.project, Path(td))
            self.assertFalse((copy.cwd / "old.o").exists())
            self.assertFalse((copy.cwd / "old.a").exists())
            self.assertFalse((copy.cwd / "build").exists())
        (self.project / "CMakeCache.txt").write_text("in-source cache")
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(ValueError, "in-source CMake cache"):
            ProjectCopy(self.project, Path(td))

    def test_project_timeout_terminates_descendant_before_it_can_write(self):
        marker = self.root / "descendant-wrote"
        started = self.root / "descendant-started"
        child = (f"from pathlib import Path; import time; Path({str(started)!r}).touch(); "
                 f"print('READY', flush=True); time.sleep(0.8); Path({str(marker)!r}).touch()")
        parent = (f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); "
                  "time.sleep(10)")
        real_popen = subprocess.Popen
        def ready_process(*args, **kwargs):
            process = real_popen(*args, **kwargs)
            self.assertEqual(process.stdout.readline(), "READY\n")
            return process
        with patch.object(autotuner.subprocess, "Popen", side_effect=ready_process), self.assertRaises(subprocess.TimeoutExpired):
            autotuner._run_project_command([sys.executable, "-c", parent], cwd=str(self.root), timeout_s=0.1)
        self.assertTrue(started.exists())
        time.sleep(0.9)
        self.assertFalse(marker.exists())


class TestGuardedApplication(unittest.TestCase):
    def test_replacement_preserves_permissions_and_rejects_stale_content(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "source.rs"
            path.write_bytes(b"old\r\n")
            path.chmod(0o751)
            source_edit.apply_source_replacement(path, expected_original=b"old\r\n", replacement=b"new\n")
            self.assertEqual(path.read_bytes(), b"new\n")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o751)
            with self.assertRaisesRegex(ValueError, "changed"):
                source_edit.apply_source_replacement(path, expected_original=b"old\r\n", replacement=b"wrong\n")
            self.assertEqual(path.read_bytes(), b"new\n")

    def test_change_during_temporary_write_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "source.rs"
            path.write_bytes(b"old\n")
            original_fsync = source_edit.os.fsync
            def concurrent_edit(fd):
                original_fsync(fd)
                path.write_bytes(b"user edit\n")
            with patch.object(source_edit.os, "fsync", side_effect=concurrent_edit), self.assertRaisesRegex(ValueError, "changed"):
                source_edit.apply_source_replacement(path, expected_original=b"old\n", replacement=b"candidate\n")
            self.assertEqual(path.read_bytes(), b"user edit\n")
            self.assertEqual(list(path.parent.glob(".source.rs.cpu-xray-*")), [])

    def test_dependency_change_prevents_application_even_when_target_is_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "source.rs"
            dependency = Path(td) / "dependency.rs"
            path.write_bytes(b"old\n")
            dependency.write_bytes(b"dependency\n")
            snapshot = {str(dependency): source_edit.source_digest(dependency)}
            dependency.write_bytes(b"user edit\n")
            with self.assertRaisesRegex(ValueError, "Source input changed"):
                source_edit.apply_source_replacement(path, expected_original=b"old\n",
                                                     replacement=b"candidate\n", expected_files=snapshot)
            self.assertEqual(path.read_bytes(), b"old\n")

    def test_application_directory_snapshot_ignores_its_own_temporary_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "source.rs"
            path.write_bytes(b"old\n")
            snapshot = {td: source_edit.source_digest(td)}
            source_edit.apply_source_replacement(path, expected_original=b"old\n",
                                                 replacement=b"candidate\n", expected_files=snapshot)
            self.assertEqual(path.read_bytes(), b"candidate\n")

    def test_splice_preserves_unrelated_newlines_and_unterminated_eof(self):
        splice = autotuner.splice_candidate_into_file_text
        self.assertEqual(splice("before\r\nold\r\nafter", 2, 2, "new\nbody\n"),
                         "before\r\nnew\r\nbody\r\nafter")
        self.assertEqual(splice("before\r\nold", 2, 2, "new\n"), "before\r\nnew")
        with self.assertRaisesRegex(ValueError, "outside"):
            splice("old\n", 1, 2, "new\n")

    def test_cli_detects_change_between_evaluation_and_application(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "lib.rs"
            source.write_text("old\n")
            response = Path(td) / "response.txt"
            response.write_text("reply")
            chunk = SimpleNamespace(file_path=str(source), language="rust", start_line=1, end_line=1)
            def evaluate(*args, **kwargs):
                source.write_text("user edit\n")
                return autotuner.AutotuneSweepReport(ok=True, function_name="f", parsed_variants_count=1,
                    compiling_variants_count=1, winning_label="default", winning_code="candidate\n",
                    parity_passed=True, abba_result=accepted_evidence())
            with patch.object(cli, "extract_optimization_chunk", return_value=chunk), patch.object(
                cli, "evaluate_and_sweep_llm_response", side_effect=evaluate
            ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = cli.main(["autotune", str(source), "--function", "f", "--response", str(response), "--apply-winner"])
            self.assertEqual(rc, 2)
            self.assertEqual(source.read_text(), "user edit\n")


if __name__ == "__main__":
    unittest.main()
