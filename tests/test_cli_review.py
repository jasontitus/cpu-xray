"""Consumer-visible CLI failures must be explicit, bounded, and machine readable."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray import cli
from cpu_xray.ir_asm_analyzer import StaticCodeProfile


class TestCLIReview(unittest.TestCase):
    def invoke(self, args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                status = cli.main(args)
            except SystemExit as error:
                status = error.code
        return status, out.getvalue(), err.getvalue()

    def test_empty_and_unknown_cpu_lists_are_rejected_before_source_access(self):
        commands = [
            ['dossier', '--phase', 'turn1'],
            ['prompt', '/missing/source', '--function', 'f'],
            ['autotune', '/missing/source', '--function', 'f', '--response', '/missing/reply'],
        ]
        for command in commands:
            for cpus in ('', ' , ', 'm2x_max'):
                with self.subTest(command=command, cpus=cpus):
                    status, out, err = self.invoke([*command, '--cpus', cpus])
                    self.assertEqual((status, out), (2, ''))
                    self.assertIn('error:', err.lower())
                    self.assertNotIn('Traceback', err)

    def test_missing_response_is_a_clear_input_error(self):
        status, out, err = self.invoke([
            'autotune', '/missing/source', '--function', 'f', '--response', '/missing/reply',
        ])
        self.assertEqual((status, out), (2, ''))
        self.assertIn('/missing/reply', err)
        self.assertNotIn('Traceback', err)

    def test_scoped_extraction_failure_never_returns_a_default_diagnosis(self):
        for command in (
            ['analyze', '/missing/source', '--function', 'f', '--cpu', 'm2_max'],
            ['dossier', '--source', '/missing/source', '--function', 'f', '--phase', 'turn1'],
            ['dossier', '--source', '/missing/source', '--function', 'f', '--phase', 'turn2'],
        ):
            with self.subTest(command=command), patch.object(
                cli, 'extract_optimization_chunk', side_effect=ValueError('ambiguous target f'),
            ):
                status, out, err = self.invoke(command)
            self.assertEqual((status, out), (2, ''))
            self.assertIn('ambiguous target f', err)

    def test_unavailable_codegen_preserves_json_but_fails_status(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'lib.rs'
            source.write_text('pub fn kernel(x: u32) -> u32 { x + 1 }\n')
            profile = StaticCodeProfile(function_name='kernel', matched_symbol='',
                                        compile_backend='rustc', isa='aarch64', available=False,
                                        unavailable_reason='target libraries are missing')
            with patch.object(cli, 'analyze_source_function', return_value=profile):
                status, out, err = self.invoke([
                    'analyze', str(source), '--function', 'kernel', '--cpu', 'm2_max',
                ])
        self.assertEqual((status, err), (2, ''))
        report = json.loads(out)
        self.assertIsNone(report['est_cycles_per_iter'])
        self.assertIn('target libraries are missing', out)

    def test_numeric_limits_reject_invalid_values(self):
        cases = [
            ['host-status', '--max-kb', '0'],
            ['discover', '--seconds', '0', '--', 'bench'],
            ['discover', '--warmup-seconds', '-1', '--', 'bench'],
            ['discover', '--warmup-seconds', 'nan', '--', 'bench'],
            ['discover', '--top', '0', '--', 'bench'],
            ['dossier', '--phase', 'turn1', '--working-set-kb', 'inf'],
            ['abba', '--base', 'base', '--cand', 'cand', '--rounds', '0'],
            ['diff-test', '--baseline', 'a.rs', '--candidate', 'b.rs', '--function', 'f', '--output-capacity', '-1'],
        ]
        for args in cases:
            with self.subTest(args=args):
                status, out, err = self.invoke(args)
                self.assertEqual((status, out), (2, ''))
                self.assertIn('error:', err.lower())

    def test_host_status_retains_live_evidence_without_known_cpu_profile(self):
        with patch.object(cli, 'resolve_cpu_profile', side_effect=ValueError('unknown host CPU')), \
             patch.object(cli, 'query_host_status', return_value={'ok': True, 'quiet_for_timing': False}):
            status, out, err = self.invoke(['host-status'])
        self.assertEqual((status, err), (0, ''))
        report = json.loads(out)
        self.assertIsNone(report['detected_profile'])
        self.assertEqual(report['profile_warning'], 'unknown host CPU')
        self.assertFalse(report['live_host']['quiet_for_timing'])

    def test_host_status_failed_requested_probe_preserves_json_and_returns_failure(self):
        for host_ok, probe_ok in ((False, True), (True, False), (False, False)):
            host = {'ok': host_ok, 'quiet_for_timing': False}
            probe = {'ok': probe_ok, 'error': None if probe_ok else 'timeout'}
            with self.subTest(host_ok=host_ok, probe_ok=probe_ok), \
                 patch.object(cli, 'resolve_cpu_profile', side_effect=ValueError('unknown CPU')), \
                 patch.object(cli, 'query_host_status', return_value=host), \
                 patch.object(cli, 'run_memory_hierarchy_probe', return_value=probe):
                status, out, err = self.invoke(['host-status', '--mem-probe', '--max-kb', '16'])
            self.assertEqual((status, err), (2, ''))
            report = json.loads(out)
            self.assertEqual(report['live_host'], host)
            self.assertEqual(report['memory_hierarchy_probe'], probe)

    def test_apply_refuses_changed_dependency_after_accepted_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, dependency, reply = root / 'lib.rs', root / 'values.rs', root / 'reply.md'
            source.write_text('pub fn kernel() -> u32 { 1 }\n')
            dependency.write_text('pub const VALUE: u32 = 1;\n')
            reply.write_text('candidate')
            original = source.read_bytes()
            snapshot = {str(dependency.resolve()): hashlib.sha256(dependency.read_bytes()).hexdigest()}
            abba = SimpleNamespace(ok=True, fixed_work=True, verdict='VERIFIED_FASTER',
                                   pmu_ok=True, residency_known=True, min_pcore_share=0.95,
                                   noise_cv_pct=1.0, quiet_for_timing=True, rounds=6,
                                   controls=[{}, {}], hardware_gate={"passed": True})

            def evaluate(*args, **kwargs):
                dependency.write_text('pub const VALUE: u32 = 2;\n')
                return SimpleNamespace(abba_result=abba, parity_passed=True,
                                       winning_code='pub fn kernel() -> u32 { 3 }\n',
                                       application_snapshot=snapshot)

            with patch.object(cli, 'evaluate_and_sweep_llm_response', side_effect=evaluate):
                status, out, err = self.invoke([
                    'autotune', str(source), '--function', 'kernel', '--response', str(reply),
                    '--cpus', 'm2_max', '--apply-winner',
                ])
            self.assertEqual((status, out), (2, ''))
            self.assertIn('changed', err.lower())
            self.assertEqual(source.read_bytes(), original)
            self.assertIn('= 2;', dependency.read_text())

    def test_diff_cli_returns_parity_result_and_failure_status(self):
        for ok, parity in ((True, True), (True, False), (False, True)):
            payload = {'ok': ok, 'parity_passed': parity,
                       'bug_category': 'BENCHMARK_EXEC_TIMEOUT' if not ok else 'NONE' if parity else 'VALUE_MISMATCH'}
            verdict = SimpleNamespace(ok=ok, parity_passed=parity, to_dict=lambda: payload)
            with self.subTest(ok=ok, parity=parity), patch.object(cli, 'run_differential_micro_fuzz', return_value=verdict):
                status, out, err = self.invoke([
                    'diff-test', '--baseline', 'a.rs', '--candidate', 'b.rs', '--function', 'f', '--no-abba',
                ])
            self.assertEqual((status, err), (0 if ok and parity else 2, ''))
            self.assertEqual(json.loads(out), payload)

    def test_abba_cli_does_not_turn_execution_failure_into_success(self):
        payload = {'ok': False, 'verdict': 'EXEC_TIMEOUT'}
        result = SimpleNamespace(ok=False, to_dict=lambda: payload)
        with patch.object(cli, 'run_abba_comparison', return_value=result):
            status, out, err = self.invoke(['abba', '--base', 'base', '--cand', 'cand', '--fixed-work'])
        self.assertEqual((status, err), (2, ''))
        self.assertEqual(json.loads(out), payload)
        for value in ('', '   '):
            status, out, err = self.invoke(['abba', '--base', value, '--cand', 'cand'])
            self.assertEqual((status, out), (2, ''))
            self.assertIn('executable command', err)

    def test_c_harness_cli_distinguishes_failed_parity_and_unavailable_execution(self):
        for ok, parity in ((True, True), (True, False), (False, None)):
            payload = {'ok': ok, 'parity_passed': parity}
            result = SimpleNamespace(ok=ok, parity_passed=parity, to_dict=lambda: payload)
            with self.subTest(ok=ok, parity=parity), patch.object(cli, 'run_c_api_harness', return_value=result):
                status, out, err = self.invoke(['c-harness', 'a.c', '--call', 'f(IN, IN_LEN, OUT, OUT_CAP)'])
            self.assertEqual((status, err), (0 if ok and parity is not False else 2, ''))
            self.assertEqual(json.loads(out), payload)

    def test_expected_subprocess_errors_are_not_tracebacks(self):
        with patch.object(cli, 'run_abba_comparison', side_effect=subprocess.TimeoutExpired('runner', 1)):
            status, out, err = self.invoke(['abba', '--base', 'base', '--cand', 'cand'])
        self.assertEqual((status, out), (2, ''))
        self.assertIn('Error:', err)
        self.assertNotIn('Traceback', err)


if __name__ == '__main__':
    unittest.main()
