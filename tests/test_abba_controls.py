"""Reject apparent gains when quiet-window or baseline A/A evidence fails."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import cli, profiler


def sample(cycles=1000, wall=100, **changes):
    return replace(profiler.ExecSample(
        'sample', 0, wall, cycles, cycles * 2, 2, 0.99, None, 1,
        pmu_ok=True, residency_known=True,
    ), **changes)


def steady():
    return [sample() for _ in range(4)]


def faster():
    return [sample(), sample(800, 80), sample(800, 80), sample()]


class TestABBAControls(unittest.TestCase):
    def compare(self, samples, **options):
        with patch.object(profiler, 'query_host_status', return_value={
            'ok': True, 'quiet_for_timing': True,
        }), patch.object(profiler, 'exec_with_counters', side_effect=samples):
            return profiler.run_abba_comparison(
                ['base'], ['candidate'], warmup=False, rounds=1,
                fixed_work=True, control=True, **options,
            )

    def test_stable_controls_preserve_real_gain_and_raw_evidence(self):
        result = self.compare(steady() + faster() + steady())
        self.assertTrue(profiler.accepts_optimization(result, parity_passed=True))
        payload = result.to_dict()
        self.assertEqual(payload['wall_speedup'], 1.25)
        self.assertEqual([r['wall_speedup'] for r in payload['controls']], [1, 1])
        self.assertEqual([len(r['samples']) for r in payload['controls']], [4, 4])

    def test_control_ratio_boundaries_use_unrounded_evidence(self):
        for numerator, accepted in ((98000, True), (102000, True), (101999, True),
                                    (98001, True), (97999, False), (102001, False)):
            for metric in ('wall', 'cycles'):
                a = sample(cycles=numerator if metric == 'cycles' else 100000,
                           wall=numerator if metric == 'wall' else 100000)
                b = sample(cycles=100000, wall=100000)
                control_samples = [a, b, b, a]
                samples = control_samples + faster() + steady() if accepted else control_samples
                with self.subTest(numerator=numerator, metric=metric):
                    result = self.compare(samples)
                    self.assertEqual(result.ok, accepted)
                    self.assertEqual(result.controls[0].wall_speedup if metric == 'wall'
                                     else result.controls[0].cycle_reduction_ratio, numerator / 100000)
                    self.assertEqual(result.verdict, 'VERIFIED_FASTER' if accepted else 'CONTROL_FAILED')

    def test_initial_control_drift_prevents_candidate_execution(self):
        result = self.compare(faster())
        self.assertFalse(result.ok)
        self.assertEqual(result.verdict, 'CONTROL_FAILED')
        self.assertEqual(result.samples, [])
        self.assertEqual(result.controls[0].wall_speedup, 1.25)
        self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))

    def test_closing_control_drift_invalidates_otherwise_verified_gain(self):
        result = self.compare(steady() + faster() + faster())
        self.assertFalse(result.ok)
        self.assertEqual(result.verdict, 'CONTROL_FAILED')
        self.assertEqual(result.wall_speedup, 1.25)
        self.assertEqual(len(result.samples), 4)
        self.assertIn('after', result.warnings[-1])
        self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))

    def test_controls_require_hardware_residency_and_stricter_noise(self):
        noisy = [sample(wall=96), sample(), sample(), sample(wall=104)]
        for samples in (
            [sample(pmu_ok=False) for _ in range(4)],
            [sample(residency_known=False, pcore_cycle_share=None) for _ in range(4)],
            [sample(pcore_cycle_share=0.89) for _ in range(4)],
            noisy,
        ):
            with self.subTest(samples=samples):
                result = self.compare(samples)
                self.assertEqual(result.verdict, 'CONTROL_FAILED')
                self.assertEqual(result.samples, [])

    def test_candidate_execution_failure_keeps_initial_control(self):
        result = self.compare(steady() + [sample(exit_code=1)])
        self.assertEqual(result.verdict, 'EXEC_FAILED')
        self.assertEqual(len(result.controls), 1)
        self.assertEqual(result.samples[0].exit_code, 1)

    def test_wait_validation_precedes_workload_execution(self):
        with patch.object(profiler, 'exec_with_counters') as execute:
            for value in (-1, float('nan'), float('inf')):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    profiler.run_abba_comparison(['base'], ['cand'], wait_quiet_s=value)
            with self.assertRaisesRegex(ValueError, 'fixed-work'):
                profiler.run_abba_comparison(['base'], ['cand'], control=True)
            execute.assert_not_called()

    def test_wait_resets_on_busy_observation(self):
        now = [0.0]
        def sleep(seconds):
            if seconds >= 1:  # not `subprocess` polling a child, as on macOS
                now[0] += seconds
        hosts = [{'quiet_for_timing': q} for q in (True, False, True, True, True, True)]
        with patch.object(profiler.time, 'monotonic', side_effect=lambda: now[0]), patch.object(
            profiler.time, 'sleep', side_effect=sleep,
        ), patch.object(profiler, 'query_host_status', side_effect=hosts), patch.object(
            profiler, 'exec_with_counters', side_effect=faster(),
        ):
            result = profiler.run_abba_comparison(
                ['base'], ['cand'], rounds=1, warmup=False, fixed_work=True, wait_quiet_s=10,
            )
        self.assertEqual(now[0], 4)
        self.assertEqual(result.verdict, 'VERIFIED_FASTER')

    def test_wait_timeout_or_failed_query_never_executes(self):
        for host, expected in (
            ({'quiet_for_timing': False, 'loadavg_1m': 9}, 'QUIET_WAIT_TIMEOUT'),
            ({'quiet_for_timing': True}, 'QUIET_WAIT_TIMEOUT'),
            ({'ok': False, 'error': 'unavailable'}, 'HOST_STATUS_UNAVAILABLE'),
        ):
            now = [0.0]
            def sleep(seconds):
                now[0] += seconds
            with self.subTest(host=host), patch.object(
                profiler.time, 'monotonic', side_effect=lambda: now[0],
            ), patch.object(profiler.time, 'sleep', side_effect=sleep), patch.object(
                profiler, 'query_host_status', return_value=host,
            ), patch.object(profiler, 'exec_with_counters') as execute:
                result = profiler.run_abba_comparison(['base'], ['cand'], wait_quiet_s=0.5)
                self.assertEqual(result.verdict, expected)
                self.assertFalse(result.ok)
                if host.get('loadavg_1m') == 9:
                    self.assertIn('last_loadavg_1m=9', result.warnings[0])
                execute.assert_not_called()

    def test_deadline_expiring_during_sleep_does_not_start_another_probe(self):
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        with patch.object(profiler.time, 'monotonic', side_effect=lambda: now[0]), patch.object(
            profiler.time, 'sleep', side_effect=sleep,
        ), patch.object(profiler, 'query_host_status', return_value={
            'ok': True, 'quiet_for_timing': False,
        }) as query, patch.object(profiler, 'exec_with_counters') as execute:
            result = profiler.run_abba_comparison(['base'], ['cand'], wait_quiet_s=0.5)
        self.assertEqual(result.verdict, 'QUIET_WAIT_TIMEOUT')
        self.assertEqual(query.call_count, 1)
        execute.assert_not_called()

    def test_cold_build_and_host_probe_share_wait_deadline(self):
        now = [0.0]
        timeouts = []

        def run(command, **kwargs):
            timeouts.append(kwargs['timeout'])
            if command[-1] == 'host-info':
                now[0] += kwargs['timeout']
                raise subprocess.TimeoutExpired(command, kwargs['timeout'])
            now[0] += 0.3  # first-use native runner compilation
            Path(command[command.index('-o') + 1]).touch()
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as td, patch.object(
            profiler, '_get_cache_root', return_value=Path(td),
        ), patch.object(profiler.time, 'monotonic', side_effect=lambda: now[0]), patch.object(
            profiler.subprocess, 'run', side_effect=run,
        ), patch.object(profiler, 'exec_with_counters') as execute:
            result = profiler.run_abba_comparison(['base'], ['cand'], wait_quiet_s=0.5)
        self.assertEqual(result.verdict, 'QUIET_WAIT_TIMEOUT')
        self.assertEqual(len(timeouts), 2)
        self.assertAlmostEqual(timeouts[0], 0.5)
        self.assertAlmostEqual(timeouts[1], 0.2)
        self.assertAlmostEqual(now[0], 0.5)
        execute.assert_not_called()

    def test_cli_failed_control_returns_nonzero_with_evidence(self):
        # Two warmups, then a baseline-vs-itself comparison with apparent gain.
        out = StringIO()
        with patch.object(profiler, 'query_host_status', return_value={'quiet_for_timing': True}), patch.object(
            profiler, 'exec_with_counters', side_effect=steady()[:2] + faster(),
        ), redirect_stdout(out):
            status = cli.main(['abba', '--base', 'base', '--cand', 'cand',
                               '--fixed-work', '--rounds', '1', '--control'])
        self.assertEqual(status, 2)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload['verdict'], 'CONTROL_FAILED')
        self.assertEqual(payload['controls'][0]['wall_speedup'], 1.25)


if __name__ == '__main__':
    unittest.main()
