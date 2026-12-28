"""Independent tests of workload boundaries, evidence tiers and candidate rejection."""
import json
from pathlib import Path
import platform
import shutil
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray.search import build, choose, classify, deduplicate, evidence, guest, plan


def rows(base, candidate, counters=True):
    def record(n):
        return [20, n, n, n*3, n*6, 0, n//2] if counters else [20, n, n, None, None, None, None]
    a, b = record(base), record(candidate)
    return [a, b, b, a, b, a, a, b] * 3


class EvidenceTests(unittest.TestCase):
    def test_reversing_order_and_missing_pmu(self):
        data = evidence.summarize(rows(100, 50), .95)
        self.assertEqual(data["ipc"], [2, 2])
        self.assertAlmostEqual(data["intervals"]["cycles"]["ratio"], 2)
        self.assertNotIn("cache_misses", data["intervals"])
        partial = [r.copy() for r in rows(100, 50)]
        partial[0][3] = None
        lost = evidence.summarize(partial, .95)
        self.assertNotIn("cycles", lost["intervals"])
        self.assertEqual(evidence.score({"32": lost}, True), 0)
        self.assertAlmostEqual(evidence.score({"32": lost}, False), 2)

    def test_incomplete_round_or_different_work_is_an_error(self):
        data = rows(90, 80)
        with self.assertRaises(ValueError):
            evidence.summarize(data[:-1], .95)
        data[-1][0] = 21
        with self.assertRaises(ValueError):
            evidence.summarize(data, .95)
        with self.assertRaises(ValueError):
            evidence.parse("1 10 10 - - - -", [32], 6, .95)

    def test_any_regression_or_control_drift_blocks_selection(self):
        def case(y):
            return evidence.summarize(rows(100, y), .95)
        control = {"32": case(100), "256": case(100)}
        good = {"32": case(60), "256": case(75)}
        self.assertEqual(evidence.decide(control, good, control, True), [])
        self.assertTrue(evidence.decide(control, good, good, True))
        self.assertTrue(evidence.decide(control, dict(good, **{"256": case(105)}), control, True))
        with self.assertRaises(ValueError):
            evidence.decide({}, good, control, True)

    def test_missing_counters_never_imply_a_counter_result(self):
        c = evidence.summarize(rows(100, 50, False), .95)
        self.assertEqual(evidence.feedback({"32": c}), [])
        self.assertNotIn("ipc", c)
        self.assertEqual(set(c["intervals"]), {"thread_ns", "wall_ns"})

    def test_feedback_identifies_cache_regression(self):
        sample = rows(100, 50)
        for r in sample:
            r[5] = 10 if r[1] == 100 else 20
        self.assertIn("32 increased cache_misses", evidence.feedback({"32": evidence.summarize(sample, .95)}))


class PlanTests(unittest.TestCase):
    def test_presets_and_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "trial"
            spec, variants = plan.load_project("q4", out)
            self.assertEqual(len(variants), 9)
            self.assertEqual(variants["expanded-2-1"]["scratch"], 1)
            self.assertIn("#define A_BYTES 16", plan.header(spec, 0))
            with self.assertRaises(FileExistsError):
                plan.load_project("s16", out)
            self.assertEqual(json.loads((out/"search.json").read_text()), spec)

    def test_overlap_bad_alignment_invalid_defines_and_large_sweeps(self):
        spec = json.loads((plan.ROOT/"s16/search.json").read_text())
        for change in ({"holdout": [256]}, {"alignment": 7}, {"train": [0]}, {"multiple": 32},
                       {"groups": [{"id": "x", "axes": {"-include": [1]}}]},
                       {"groups": [{"id": "x", "axes": {"VAL": list(range(65))}}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan.validate(dict(spec, **change))

    def test_identical_binaries_are_screened_once_and_steal_cannot_recommend(self):
        rows = {n: {"binary_sha256": "abc", "status": "built", "scratch_bytes": 0} for n in ("a", "b")}
        deduplicate(rows)
        self.assertEqual(rows["b"]["duplicate_of"], "a")
        result = {"reasons": [], "selected": "a", "recommended": None, "host_steal_fraction": .4}
        classify(result)
        self.assertEqual(result["trial"], "a")
        self.assertIsNone(result["recommended"])

    def test_strongest_worst_case_then_smaller_on_a_tie(self):
        self.assertIsNone(choose({"a": {"score": 1}, "b": {"status": "rejected"}}))
        self.assertEqual(choose({"a": {"score": 2, "text_bytes": 7},
                                 "b": {"score": 2, "text_bytes": 4}}), "b")

    def test_guest_reduction_is_never_a_local_recommendation(self):
        counts = {"32": {"reference": 12, "kernel": 5}, "64": {"reference": 20, "kernel": 10}}
        for final, status in [(10, "guest_instruction_reduction"), (21, "no_holdout_gain")]:
            counts["64"]["kernel"] = final
            data = {"variants": {"x": {"status": "built", "text_bytes": 10}}, "target": {}}
            with patch.object(build, "emulate", return_value=counts):
                guest(data, Path("."), {"train": [32], "holdout": [64]})
            self.assertEqual(data["verdict"], status)
            self.assertIsNone(data["recommended"])

    def test_trace_requires_complete_reference_and_kernel(self):
        symbols = {"reference": (1, 3), "kernel": (10, 4), "end_trace": (90, 2)}
        def trace(pcs):
            return build.trace_counts([f"Trace 0: 0 [0/{n:x}/0]".encode() for n in pcs], symbols, [32])
        self.assertEqual(trace([1,2,10,11,11,90])["32"]["kernel"], 3)
        for bad in ([1,2], [10], [1,10,10], [1,10,2], [1,2,10,11], [1,90]):
            with self.assertRaises(ValueError):
                trace(bad)

    @unittest.skipUnless(shutil.which("clang") and shutil.which("llvm-nm") and shutil.which("llvm-size")
                         and platform.system() in ("Darwin", "Linux"), "needs Clang and LLVM")
    def test_real_compilation_bounds_and_parity(self):
        spec = json.loads((plan.ROOT/"s16/search.json").read_text())
        source = plan.specialize((plan.ROOT/"s16/kernel.c").read_text(), {"STRATEGY": 1, "UNROLL": 2})
        ref = (plan.ROOT/"s16/reference.c").read_bytes()
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            t = build.target()
            valid = build.compile_pair(work/"test", t, spec, 0, source, ref, None, False)
            self.assertGreater(valid["edge_checks"], 100)
            self.assertEqual(build.compile_pair(work/"size", t, spec, 0, source, ref, 1, False)["status"],
                             "over_text_budget")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                build.compile_pair(work/"bad", t, spec, 0, source.replace("32767u", "0u"), ref, None, False)
