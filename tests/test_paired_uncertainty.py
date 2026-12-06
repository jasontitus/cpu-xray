"""Paired-round intervals preserve block identity and fail closed on bad evidence."""
from copy import deepcopy
from dataclasses import replace
import math
import random
import unittest
from unittest.mock import patch

from cpu_xray import profiler


def evidence(ratios=(1.25,) * 5, *, cycle_ratios=None, scales=None, drift=1.0,
             baseline_label="baseline", candidate_label="candidate"):
    cycle_ratios = ratios if cycle_ratios is None else cycle_ratios
    scales = [1.0] * len(ratios) if scales is None else scales
    samples = []
    for round_index, (ratio, cycle_ratio, scale) in enumerate(zip(ratios, cycle_ratios, scales)):
        for position in range(4):
            baseline = (position in (0, 3)) == (round_index % 2 == 0)
            wall = 128 * scale * drift ** position / (1 if baseline else ratio)
            cycles = 1024 * scale * drift ** position / (1 if baseline else cycle_ratio)
            samples.append(profiler.ExecSample(
                label=baseline_label if baseline else candidate_label,
                exit_code=0, wall_ms=wall, cycles=cycles, instructions=cycles * 2,
                ipc=2, pcore_cycle_share=0.99, energy_mj=None, peak_rss_mb=1,
                pmu_ok=True, residency_known=True,
            ))
    return profiler.ABBAResult(
        ok=True, rounds=len(ratios), baseline_label=baseline_label,
        candidate_label=candidate_label, baseline_median_ms=128,
        candidate_median_ms=100, wall_speedup=1.28, cycle_reduction_ratio=1.28,
        instruction_ratio_cand_over_base=1, baseline_ipc=2, candidate_ipc=2,
        min_pcore_share=0.99, noise_cv_pct=0, verdict="VERIFIED_FASTER",
        samples=samples, pmu_ok=True, residency_known=True, quiet_for_timing=True,
        fixed_work=True,
    )


class TestPairedUncertainty(unittest.TestCase):
    def test_deterministic_percentiles_have_known_geometric_values(self):
        # Round log-ratios are [0, 0, 0, 0, log(2)]. The 95% bootstrap
        # binomial count interval is [0, 3], not an interval over unpaired runs.
        result = evidence((1, 1, 1, 1, 2), cycle_ratios=(1, 1, 1, 1, 4))
        global_rng = random.getstate()
        diagnostic = deepcopy(result.compute_uncertainty())
        self.assertEqual(random.getstate(), global_rng)
        self.assertEqual(result.compute_uncertainty(), diagnostic)
        self.assertEqual(diagnostic["method"], "paired_round_percentile_bootstrap")
        self.assertEqual(diagnostic["confidence_level"], 0.95)
        self.assertTrue(diagnostic["available"])
        self.assertIsNone(diagnostic["reason"])
        self.assertEqual(diagnostic["rounds"], 5)
        for metric, base in (("wall", 2), ("cycles", 4)):
            interval = diagnostic[metric]
            self.assertAlmostEqual(interval["ratio"], base ** (1 / 5))
            self.assertAlmostEqual(interval["lower"], 1)
            self.assertAlmostEqual(interval["upper"], base ** (3 / 5))
        self.assertEqual(result.to_dict()["uncertainty"], diagnostic)
        self.assertFalse(profiler.uncertainty_supports_gain(result))

    def test_neutral_gains_losses_and_disagreeing_metrics(self):
        for wall, cycles, supported in ((1, 1, False), (2, 2, True),
                                         (0.5, 0.5, False), (2, 0.5, False),
                                         (1, 2, False), (2, 1, False)):
            with self.subTest(wall=wall, cycles=cycles):
                result = evidence((wall,) * 5, cycle_ratios=(cycles,) * 5)
                diagnostic = result.compute_uncertainty()
                self.assertTrue(diagnostic["available"])
                for metric, ratio in (("wall", wall), ("cycles", cycles)):
                    for key in ("ratio", "lower", "upper"):
                        self.assertAlmostEqual(diagnostic[metric][key], ratio)
                self.assertEqual(profiler.uncertainty_supports_gain(result), supported)

    def test_paired_drift_retains_round_ratios_not_global_run_variance(self):
        # Multiplicative linear-in-log position drift cancels within each palindrome;
        # the large round-to-round scale change must not be resampled independently.
        result = evidence((2,) * 6, scales=(1, 16, 2, 64, 4, 256), drift=2)
        diagnostic = result.compute_uncertainty()
        self.assertTrue(profiler.uncertainty_supports_gain(result))
        for metric in ("wall", "cycles"):
            for value in diagnostic[metric].values():
                self.assertAlmostEqual(value, 2)
        neutral = evidence((1,) * 6, scales=(1, 16, 2, 64, 4, 256), drift=2)
        neutral.compute_uncertainty()
        self.assertFalse(profiler.uncertainty_supports_gain(neutral))

    def test_identical_labels_still_use_known_positions(self):
        result = evidence((2,) * 5, baseline_label="same", candidate_label="same")
        diagnostic = result.compute_uncertainty()
        self.assertAlmostEqual(diagnostic["wall"]["ratio"], 2)
        self.assertTrue(profiler.uncertainty_supports_gain(result))

    def test_missing_incomplete_and_mismatched_rounds_are_unavailable(self):
        missing = evidence()
        missing.samples = []
        incomplete = evidence()
        incomplete.samples.pop()
        extra = evidence()
        extra.samples.append(extra.samples[0])
        wrong_count = evidence()
        wrong_count.rounds = 6
        for result in (missing, incomplete, extra, wrong_count, evidence((2,) * 4), evidence(())):
            with self.subTest(rounds=result.rounds, samples=len(result.samples)):
                diagnostic = result.compute_uncertainty()
                self.assertFalse(diagnostic["available"])
                self.assertTrue(diagnostic["reason"])
                self.assertIsNone(diagnostic["wall"])
                self.assertIsNone(diagnostic["cycles"])
                self.assertFalse(profiler.uncertainty_supports_gain(result))
        self.assertEqual(incomplete.uncertainty["rounds"], 4)

    def test_invalid_execution_and_order_do_not_drop_blocks(self):
        for changes in ({"label": "other"}, {"exit_code": 1}, {"timed_out": True},
                        {"error": "measurement failed"}):
            result = evidence()
            result.samples[6] = replace(result.samples[6], **changes)
            with self.subTest(changes=changes):
                diagnostic = result.compute_uncertainty()
                self.assertFalse(diagnostic["available"])
                self.assertIsNone(diagnostic["wall"])
                self.assertIsNone(diagnostic["cycles"])
        result = evidence()
        result.samples[0] = None
        self.assertFalse(result.compute_uncertainty()["available"])
        result = evidence()
        result.ok = False
        self.assertFalse(result.compute_uncertainty()["available"])

    def test_bad_numeric_samples_invalidate_the_affected_metric(self):
        for attribute, metric, other in (("wall_ms", "wall", "cycles"),
                                          ("cycles", "cycles", "wall"),
                                          ("instructions", "cycles", "wall")):
            for invalid in (None, 0, -1, float("nan"), float("inf"), -float("inf"), "1", True):
                with self.subTest(attribute=attribute, invalid=invalid):
                    result = evidence()
                    setattr(result.samples[4], attribute, invalid)
                    diagnostic = result.compute_uncertainty()
                    self.assertFalse(diagnostic["available"])
                    self.assertIsNone(diagnostic[metric])
                    self.assertIsNotNone(diagnostic[other])
                    self.assertIn(metric, diagnostic["reason"])
                    self.assertFalse(profiler.uncertainty_supports_gain(result))

    def test_unavailable_pmu_keeps_wall_only_without_supporting_gain(self):
        for aggregate in (False, True):
            result = evidence()
            if aggregate:
                result.pmu_ok = False
            else:
                result.samples[7].pmu_ok = False
            diagnostic = result.compute_uncertainty()
            self.assertFalse(diagnostic["available"])
            self.assertIsNotNone(diagnostic["wall"])
            self.assertIsNone(diagnostic["cycles"])
            self.assertIn("PMU", diagnostic["reason"])
            self.assertFalse(profiler.uncertainty_supports_gain(result))

    def test_unrepresentable_ratios_do_not_publish_infinite_or_zero_intervals(self):
        for baseline, candidate in ((1e308, 1e-308), (1e-308, 1e308)):
            result = evidence()
            for sample in result.samples:
                sample.wall_ms = baseline if sample.label == "baseline" else candidate
            diagnostic = result.compute_uncertainty()
            self.assertFalse(diagnostic["available"])
            self.assertIsNone(diagnostic["wall"])
            self.assertIn("representable", diagnostic["reason"])

    def test_constant_nonregression_floor_is_not_lost_to_log_cancellation(self):
        result = evidence()
        for sample in result.samples:
            value = 98 if sample.label == "baseline" else 100
            sample.wall_ms = float(value)
            sample.cycles = value
        diagnostic = result.compute_uncertainty()
        self.assertTrue(diagnostic["available"])
        for metric in ("wall", "cycles"):
            for value in diagnostic[metric].values():
                self.assertGreaterEqual(value, 0.98)
                self.assertAlmostEqual(value, 0.98, places=15)

    def test_adjacent_float_gains_survive_large_counter_logs(self):
        result = evidence()
        for sample in result.samples:
            baseline = sample.label == "baseline"
            sample.wall_ms = math.nextafter(128.0, math.inf) if baseline else 128.0
            sample.cycles = 2 ** 60 + (256 if baseline else 0)
        diagnostic = result.compute_uncertainty()
        for metric in ("wall", "cycles"):
            for value in diagnostic[metric].values():
                self.assertEqual(value, math.nextafter(1.0, math.inf))

    def test_extreme_within_round_quotients_cancel_without_overflow(self):
        result = evidence()
        for start in range(0, len(result.samples), 4):
            values = (1e308, 1e-308, 1e308, 1e-308)
            for offset, value in enumerate(values):
                result.samples[start + offset].wall_ms = value
        diagnostic = result.compute_uncertainty()
        self.assertTrue(diagnostic["available"])
        self.assertEqual(diagnostic["wall"], {"ratio": 1.0, "lower": 1.0, "upper": 1.0})

    def test_helper_rejects_missing_or_malformed_intervals(self):
        result = evidence()
        self.assertFalse(profiler.uncertainty_supports_gain(result))
        valid = deepcopy(result.compute_uncertainty())
        for metric in ("wall", "cycles"):
            for changes in ({"lower": None}, {"lower": 1}, {"lower": math.nan},
                            {"lower": math.inf}, {"lower": True}, {"upper": 1},
                            {"ratio": 0}, {"upper": "2"}):
                result.uncertainty = deepcopy(valid)
                result.uncertainty[metric].update(changes)
                with self.subTest(metric=metric, changes=changes):
                    self.assertFalse(profiler.uncertainty_supports_gain(result))
        for changes in ({"available": False}, {"wall": None}, {"cycles": {}},
                        {"rounds": 4}, {"rounds": 6}, {"confidence_level": 0.5},
                        {"method": "unpaired"}):
            result.uncertainty = dict(valid, **changes)
            self.assertFalse(profiler.uncertainty_supports_gain(result))

    def test_warnings_explain_limitations_without_replacing_acceptance(self):
        result = evidence((1,) * 5)
        result.compute_uncertainty()
        result.compute_uncertainty()
        self.assertFalse(profiler.uncertainty_supports_gain(result))
        # The preexisting global gates still evaluate their original evidence.
        self.assertTrue(profiler.accepts_optimization(result, parity_passed=True))
        self.assertTrue(any("small samples" in warning for warning in result.warnings))
        self.assertTrue(any("independent" in warning for warning in result.warnings))
        self.assertTrue(any("multiple-selection" in warning for warning in result.warnings))
        self.assertTrue(any("separate confirmation" in warning for warning in result.warnings))

    def test_real_comparison_path_publishes_diagnostics_without_new_global_gate(self):
        for ratios in ((2,) * 5, (2,) * 4):
            samples = evidence(ratios).samples
            with patch.object(profiler, "query_host_status", return_value={"quiet_for_timing": True}), patch.object(
                profiler, "exec_with_counters", side_effect=samples
            ):
                result = profiler.run_abba_comparison(
                    ["baseline"], ["candidate"], rounds=len(ratios), warmup=False, fixed_work=True,
                )
            self.assertTrue(profiler.accepts_optimization(result, parity_passed=True))
            self.assertEqual(profiler.uncertainty_supports_gain(result), len(ratios) >= 5)
            self.assertEqual(result.uncertainty["available"], len(ratios) >= 5)

    def test_failed_comparison_publishes_unavailable_diagnostics(self):
        failed = replace(evidence().samples[0], exit_code=1)
        with patch.object(profiler, "query_host_status", return_value={"quiet_for_timing": True}), patch.object(
            profiler, "exec_with_counters", return_value=failed
        ):
            result = profiler.run_abba_comparison(["baseline"], ["candidate"], warmup=False, rounds=5)
        self.assertFalse(result.ok)
        self.assertFalse(result.uncertainty["available"])
        self.assertIsNone(result.uncertainty["wall"])
        self.assertIsNone(result.uncertainty["cycles"])
        self.assertFalse(profiler.uncertainty_supports_gain(result))


if __name__ == "__main__":
    unittest.main()
