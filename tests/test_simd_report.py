"""Release SIMD reporting preserves artifact integrity and sampling semantics."""
import json
import unittest
from unittest.mock import patch

from cpu_xray.cpu_profiles import CPU_PROFILES
from cpu_xray import release_compare, sampled_mca
from cpu_xray.simd_report import analyze_simd_profile
import test_release_compare as fixtures


class SimdReportTests(unittest.TestCase):
    # Reuse the verified Mach-O/UUID fixture and mocked LLVM tools, not its tests.
    def setUp(self):
        fixtures.ReleaseDiagnosticsTests.setUp(self)
        finder = patch.object(fixtures.analyzer, "_find_llvm_tool",
                              side_effect=lambda name: None if name == "atos" else "/mock/" + name)
        finder.start()
        self.addCleanup(finder.stop)

    def test_recommendation_categories_expose_unequal_leaf_heat(self):
        artifact = self.artifact("weighted_advice",
                                 ["ldr q0, [sp, #16]", "ldr q1, [x0]", "ret"],
                                 weights={0: 5.0, 4: 30.0})
        result = self.analyze(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        memory = next(item for item in result["recommendations"] if item["id"] == "simd_memory")
        evidence = memory["evidence"]
        self.assertEqual(evidence["category_counts"], {"memory": 2, "stack": 1})
        self.assertEqual(evidence["sample_weight_by_category"], {"memory": 35, "stack": 5})
        self.assertEqual(evidence["workload_sample_pct_by_category"], {"memory": 35, "stack": 5})
        self.assertEqual(evidence["total_sample_weight"], 100)
        self.assertEqual(result["sampled_summary"]["own_sample_weight"], 35)
        self.assertIn("overlap", evidence["sample_weight_interpretation"])
        self.assertIn("not causal", evidence["sample_weight_interpretation"])

    artifact = fixtures.ReleaseDiagnosticsTests.artifact
    save = fixtures.ReleaseDiagnosticsTests.save
    run_tool = fixtures.ReleaseDiagnosticsTests.run_tool

    def analyze(self, artifact, cpu="m1"):
        return analyze_simd_profile(artifact["profile"], "inner", self.source, CPU_PROFILES[cpu])

    def test_straight_line_kernel_and_default_cycle_requirement(self):
        artifact = self.artifact("straight", ["fadd v0.4s, v1.4s, v2.4s", "ret"])
        result = self.analyze(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["static_summary"]["kind_counts"]["vector"], 1)
        self.assertEqual(result["sampled_summary"]["kind_sample_weights"]["vector"], 40)
        self.assertEqual(result["provenance"]["native_enclosing_symbol"], "release_outer")
        provenance = result["provenance"]
        self.assertFalse(provenance["cycle_search_performed"])
        self.assertEqual(provenance["path_evidence"], "verified native enclosure; no execution path inferred")
        self.assertNotIn("Bounded cycle search", provenance["limitations"])
        self.assertNotIn("Calls remain unsupported", provenance["limitations"])
        default = sampled_mca.select_sampled_region(artifact["profile"], "inner", self.source, "aarch64")
        self.assertFalse(default.available)
        self.assertIn("cycle", default.unavailable_reason)
        json.dumps(result)

    def test_scalar_fp_and_transfers_are_not_vector_heat(self):
        artifact = self.artifact("mixed", ["fadd v0.4s, v1.4s, v2.4s", "fadd d0, d1, d2", "ldr q0, [x0]", "ret"],
                                 weights={0: 10.0, 4: 20.0, 8: 5.0, 64: 15.0})
        result = self.analyze(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        summary = result["sampled_summary"]
        self.assertEqual(summary["kind_sample_weights"]["vector"], 10)
        self.assertEqual(summary["kind_sample_weights"]["scalar_fp"], 20)
        self.assertEqual(summary["kind_sample_weights"]["transfer"], 5)
        self.assertEqual(summary["total_sample_weight"], 100)
        self.assertEqual(summary["kind_workload_sample_pct"]["vector"], 10)
        self.assertEqual(summary["own_sample_weight"], 35)
        self.assertEqual(sum(item["sample_weight"] for item in result["hot_instructions"]), 35)

    def test_unmapped_leaf_retains_workload_denominator(self):
        artifact = self.artifact("unmapped", ["fadd v0.4s, v1.4s, v2.4s", "ret"], weights={0: 20.0, 2: 30.0})
        result = self.analyze(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        summary = result["sampled_summary"]
        self.assertEqual(summary["total_sample_weight"], 100)
        self.assertEqual(summary["kind_workload_sample_pct"]["vector"], 20)
        self.assertEqual(summary["unmapped_sample_weight"], 30)
        self.assertEqual(summary["kind_sample_weights"]["unknown"], 30)
        self.assertEqual(summary["own_sample_weight"], 50)
        self.assertEqual(len(result["hot_instructions"]), 1)

    def test_serialized_instruction_or_source_forgery_is_rejected(self):
        for field in ("instruction", "source"):
            with self.subTest(field=field):
                artifact = self.artifact("forged_" + field, ["fadd d0, d1, d2", "ret"])
                document = json.loads(artifact["profile"].read_text())
                site = document["sampled_code"]["sites"][0]
                if field == "instruction":
                    site["instruction"] = "fadd v0.4s, v1.4s, v2.4s"
                else:
                    site["inline_frames"][0]["line"] = 999
                artifact["profile"].write_text(json.dumps(document))
                result = self.analyze(artifact)
                self.assertFalse(result["available"])
                self.assertTrue(result["unavailable_reason"])
                self.assertEqual(result["hot_instructions"], [])
                self.assertEqual(result["recommendations"], [])

    def test_modified_executable_or_debug_artifact_is_unavailable(self):
        for field in ("binary", "debug"):
            with self.subTest(field=field):
                artifact = self.artifact("changed_" + field, ["fadd v0.4s, v1.4s, v2.4s", "ret"])
                artifact[field].write_bytes(artifact[field].read_bytes() + b"changed")
                result = self.analyze(artifact)
                self.assertFalse(result["available"])
                self.assertIn("mismatch", result["unavailable_reason"])

    def test_final_artifact_recheck_failure_does_not_publish_evidence(self):
        artifact = self.artifact("race", ["fadd v0.4s, v1.4s, v2.4s", "ret"])
        with patch.object(release_compare._Artifact, "recheck", side_effect=[None, ValueError("Artifact changed")]):
            result = self.analyze(artifact)
        self.assertFalse(result["available"])
        self.assertEqual(result["unavailable_reason"], "Artifact changed")
        self.assertEqual(result["static_summary"], {})

    def test_scalable_width_is_unknown_not_cpu_width(self):
        artifact = self.artifact("scalable", ["fadd z0.s, p0/m, z0.s, z1.s", "ret"])
        result = self.analyze(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        classification = result["hot_instructions"][0]["classification"]
        self.assertTrue(classification["scalable"])
        self.assertIsNone(classification["width_bits"])
        self.assertEqual(result["sampled_summary"]["width_sample_weights"], {})
        self.assertEqual(result["sampled_summary"]["scalable_sample_weight"], 40)

    def test_fresh_frames_and_unknown_source_status(self):
        artifact = self.artifact("source", ["fadd v0.4s, v1.4s, v2.4s", "fadd d0, d1, d2", "ret"],
                                 weights={0: 10.0, 4: 20.0}, frames={4: []})
        result = self.analyze(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        records = {item["object_address"]: item for item in result["hot_instructions"]}
        known = records[hex(artifact["start"])]
        unknown = records[hex(artifact["start"] + 4)]
        self.assertEqual(known["inline_frames"][0]["file"], str(self.source))
        self.assertEqual(known["inline_frames"][0]["line"], 10)
        self.assertEqual(unknown["inline_frames"], [])
        self.assertNotEqual(unknown["source_status"], "available")

    def test_unsampled_vector_code_is_not_recommendation_evidence(self):
        artifact = self.artifact("cold", ["fadd d0, d1, d2", "tbl v0.16b, {{v1.16b}}, v2.16b", "ret"])
        result = self.analyze(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["static_summary"]["kind_counts"]["vector"], 1)
        self.assertEqual(result["sampled_summary"]["kind_counts"].get("vector", 0), 0)
        self.assertEqual(result["hot_instructions"][0]["classification"]["kind"], "scalar_fp")
        self.assertTrue(all(item["evidence_kind"] == "sampled" for item in result["recommendations"]))

    def test_wrong_isa_is_unavailable(self):
        artifact = self.artifact("wrong_isa", ["fadd v0.4s, v1.4s, v2.4s", "ret"])
        cpu = next(profile for profile in CPU_PROFILES.values() if profile.isa == "x86_64")
        result = analyze_simd_profile(artifact["profile"], "inner", self.source, cpu)
        self.assertFalse(result["available"])


if __name__ == "__main__":
    unittest.main()
