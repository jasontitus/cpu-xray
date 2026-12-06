"""Evidence joins cannot promote cold code, arbitrary telemetry or missing proof."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import simd_review as review
from cpu_xray.cpu_profiles import CPU_PROFILES
from cpu_xray.simd import classify_instruction
import test_release_compare as fixtures


class SimdReviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.profile = self.directory / "profile.json"
        self.profile.write_text("{}")
        self.input = self.directory / "input.json"
        self.input.write_text('["abcdefghijklmnop", "short"]')
        self.cpu = CPU_PROFILES["m1"]
        self.simd, self.dep = self.reports()

    def reports(self, instructions=None, weights=None):
        isa = self.cpu.isa
        instructions = instructions or (["add x0, x0, #1", "b.ne 0x1000"] if isa == "aarch64"
                                        else ["add rax, 1", "jne 0x1000"])
        weights = weights if weights is not None else {0: 20.0}
        addresses = [hex(0x1000 + index * 4) for index in range(len(instructions))]
        provenance = {
            "evidence_kind": "retained_release_sampled_instructions",
            "profile_path": str(self.profile), "artifact": "release", "artifact_sha256": "a" * 64,
            "image_uuid": "F0374DA7-3DCD-4C8A-A904-93DFA720D5CE",
            "architecture": "arm64" if isa == "aarch64" else "x86_64",
            "runtime_load_address": "0x1000", "debug_artifact_path": "", "debug_artifact_sha256": "",
            "requested_function": "target", "requested_source": "source.c", "resolved_function": "target",
            "resolved_source": "source.c", "native_enclosing_symbol": "outer", "function_start": "0x1000",
            "function_end": "0x1100", "total_sample_weight": 100.0,
        }
        hot = [{"object_address": addresses[index], "instruction": instruction,
                "sample_weight": weights[index], "workload_sample_pct": weights[index],
                "classification": classify_instruction(instruction, isa)}
               for index, instruction in enumerate(instructions) if weights.get(index, 0) > 0]
        simd = {"available": True, "unavailable_reason": "", "mode": "sampled_simd",
                "provenance": {**provenance, "simd_scope": "native_enclosure_not_exclusive_inline_symbol"},
                "hot_instructions": hot, "static_summary": {"kind_counts": {"vector": 100}},
                "sampled_summary": {"unmapped_sample_weight": 0}, "recommendations": [{"id": "retained_existing_advice"}]}
        edge = {"kind": "RAW", "producer_address": addresses[0], "consumer_address": addresses[0],
                "register": "x0" if isa == "aarch64" else "rax", "bit_start": 0, "bit_end": 64,
                "iteration_distance": 1}
        dep = {"available": True, "unavailable_reason": "", "mode": "release_dependencies", "isa": isa,
               "provenance": {**provenance, "selected_addresses": addresses,
                              "sampled_pc_weights": [{"object_address": site["object_address"], "sample_weight": site["sample_weight"]} for site in hot],
                              "selected_sample_weight": sum(weights.values())},
               "instructions": [{"address": address, "instruction": instruction, "size": 4}
                                for address, instruction in zip(addresses, instructions)],
               "decoder": {"name": "capstone", "bytes_source": "retained release executable"},
               "dependencies": [edge], "loop_carried_dependencies": [edge], "unresolved_reads": [],
               "unproven_effects": [], "chain_confidence": "decoder_verified_register_raw_on_selected_path",
               "memory_dependencies": {"available": False, "reason": "not analyzed"},
               "limitations": ["Register RAWs are not memory independence proof."]}
        return simd, dep

    def run_review(self, **kwargs):
        with patch.object(review.simd_report, "analyze_simd_profile", return_value=self.simd), \
                patch.object(review.dependencies, "analyze_dependencies", return_value=self.dep):
            return review.review_simd(self.profile, "target", "source.c", self.cpu,
                                      workload_path=self.input, **kwargs)

    def ids(self, result):
        return {item["id"] for item in result["recommendations"]}

    def test_scalar_candidate_cites_only_sampled_cycle_and_flags_recurrence(self):
        result = self.run_review()
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertIn("simd_scalar_batching", self.ids(result))
        candidate = result["recommendations"][0]
        evidence = candidate["evidence"]
        self.assertEqual(evidence["release_sites"][0]["sample_weight"], 20)
        self.assertEqual(evidence["total_sample_weight"], 100)
        self.assertEqual([item["object_address"] for item in evidence["release_sites"]], ["0x1000"])
        self.assertEqual(evidence["dependency_caveats"]["loop_carried_dependencies"], self.dep["dependencies"])
        self.assertFalse(evidence["dependency_caveats"]["independence_proven"])
        self.assertIn("caller_attested", evidence["workload_association"])
        self.assertIn("recurrences", " ".join(candidate["conditions"]))
        self.assertIn("ABBA", candidate["validation"])
        self.assertIn("tails", candidate["validation"])
        json.dumps(result, allow_nan=False)

    def test_scalar_negation_does_not_suppress_conditional_loop_review(self):
        self.simd, self.dep = self.reports(["neg x0, x0", "b.ne 0x1000"])
        result = self.run_review()
        self.assertIn("simd_scalar_batching", self.ids(result))
        candidate = result["recommendations"][0]
        self.assertFalse(candidate["evidence"]["dependency_caveats"]["independence_proven"])
        self.assertEqual(candidate["evidence"]["dependency_caveats"]["loop_carried_dependencies"],
                         self.dep["loop_carried_dependencies"])

    def test_no_raw_edges_do_not_establish_independence(self):
        self.dep["dependencies"] = []
        self.dep["loop_carried_dependencies"] = []
        result = self.run_review()
        candidate = result["recommendations"][0]
        self.assertFalse(candidate["evidence"]["dependency_caveats"]["independence_proven"])
        self.assertIn("missing RAW", " ".join(candidate["conditions"]))

    def test_mismatched_or_missing_verified_provenance_fails_closed(self):
        original = copy.deepcopy(self.dep)
        for field, value in (("artifact_sha256", "b" * 64), ("image_uuid", "wrong"),
                             ("architecture", "x86_64"), ("function_start", "0x1004"),
                             ("native_enclosing_symbol", "other"), ("requested_function", "other"),
                             ("debug_artifact_sha256", "c" * 64), ("resolved_source", "other.c")):
            with self.subTest(field=field):
                self.dep = copy.deepcopy(original)
                self.dep["provenance"][field] = value
                result = self.run_review()
                self.assertFalse(result["available"])
                self.assertFalse(result["recommendations"])
                self.assertIn(field, result["unavailable_reason"])
                self.assertEqual(result["simd_report"]["recommendations"], self.simd["recommendations"])
        self.dep = original
        del self.dep["provenance"]["artifact_sha256"]
        self.assertFalse(self.run_review()["available"])

    def test_selected_address_and_weight_mismatches_fail_closed(self):
        original = copy.deepcopy(self.dep)
        for change in (lambda dep: dep["provenance"]["selected_addresses"].reverse(),
                       lambda dep: dep["provenance"]["sampled_pc_weights"][0].update(sample_weight=21),
                       lambda dep: dep["provenance"]["sampled_pc_weights"][0].update(object_address="0x1010"),
                       lambda dep: dep["provenance"].update(selected_sample_weight=21),
                       lambda dep: dep["instructions"][0].update(size=1000)):
            self.dep = copy.deepcopy(original)
            change(self.dep)
            result = self.run_review()
            self.assertFalse(result["available"], result)
            self.assertFalse(result["recommendations"])

    def test_unknown_semantics_and_decoder_failure_retain_simd_diagnostics(self):
        for reason in ("Capstone unavailable", "Unsupported instruction semantics: EVEX", "Unsupported instruction semantics: SVE"):
            with self.subTest(reason=reason):
                self.dep.update(available=False, unavailable_reason=reason)
                result = self.run_review()
                self.assertFalse(result["available"])
                self.assertEqual(result["simd_report"], self.simd)
                self.assertFalse(result["recommendations"])
                self.assertIn("no joined proof", result["unavailable_reason"])
        self.simd, self.dep = self.reports(["unreviewed x0, x1", "b.ne 0x1000"])
        result = self.run_review()
        self.assertFalse(result["recommendations"])
        self.assertIn("Unknown", " ".join(result["blockers"]))

    def test_decoder_supported_unclassified_setup_is_not_promoted_as_vector_evidence(self):
        self.simd, self.dep = self.reports(["tbl v0.16b, {v1.16b}, v2.16b", "mneg x3, x4, x5", "b.ne 0x1000"])
        result = self.run_review()
        self.assertIn("simd_vector_domain_shuffle", self.ids(result))
        self.assertNotIn("simd_scalar_batching", self.ids(result))
        evidence = result["recommendations"][0]["evidence"]
        self.assertEqual(evidence["dependency_caveats"]["unclassified_selected_addresses"], ["0x1004"])
        self.assertEqual([site["object_address"] for site in evidence["release_sites"]], ["0x1000"])

    def test_other_inline_heat_inside_selected_cycle_cannot_enable_short_string_advice(self):
        self.simd, self.dep = self.reports(["add x0, x0, #1", "add v0.16b, v1.16b, v2.16b", "b.ne 0x1000"], weights={0: 10, 1: 30})
        # SIMD reports all enclosure heat; dependency selection matches only
        # the requested inline target's first PC, not the neighboring vector PC.
        self.dep["provenance"]["sampled_pc_weights"] = [{"object_address": "0x1000", "sample_weight": 10}]
        self.dep["provenance"]["selected_sample_weight"] = 10
        result = self.run_review(workload_domain="json-strings")
        self.assertFalse(result["recommendations"])

    def test_cold_and_unmapped_heat_cannot_enable_candidates(self):
        self.simd, self.dep = self.reports(weights={})
        self.simd["sampled_summary"]["unmapped_sample_weight"] = 50
        self.simd["hot_instructions"] = [{"object_address": "0x1080", "instruction": "tbl v0.16b, {v1.16b}, v2.16b",
                                         "sample_weight": 40, "classification": {"kind": "vector"}}]
        result = self.run_review()
        self.assertFalse(result["recommendations"])
        self.assertIn("No positively sampled", " ".join(result["blockers"]))

    def test_already_vectorized_selected_cycle_is_not_scalar_candidate(self):
        self.simd, self.dep = self.reports(["add x0, x0, #1", "add v0.16b, v1.16b, v2.16b", "b.ne 0x1000"])
        result = self.run_review()
        self.assertNotIn("simd_scalar_batching", self.ids(result))
        self.assertTrue(result["blockers"])

    def test_short_json_strings_enable_simpler_vector_path_only_with_hot_vector(self):
        self.input.write_text('["a", "bb", ""]')
        self.simd, self.dep = self.reports(["add v0.16b, v1.16b, v2.16b", "b.ne 0x1000"])
        result = self.run_review(workload_domain="json-strings")
        self.assertEqual(self.ids(result), {"simd_short_string_narrow"})
        self.assertEqual(result["workload_metrics"]["short_strings"], 3)
        self.assertIn("encoded", result["recommendations"][0]["hypothesis"])
        self.assertIn("NEON", " ".join(result["recommendations"][0]["conditions"]))
        self.simd, self.dep = self.reports(["add v0.16b, v1.16b, v2.16b", "b.ne 0x1000"], weights={1: 20})
        self.assertFalse(self.run_review(workload_domain="json-strings")["recommendations"])

    def test_empty_and_small_workloads_do_not_enable_scalar_batching(self):
        for data, domain in (("", "bytes"), ("[]", "bytes"), ('[""]', "json-strings"),
                             ('["x"]', "json-strings"), ("1", "json-structurals")):
            with self.subTest(data=data, domain=domain):
                self.input.write_text(data)
                result = self.run_review(workload_domain=domain)
                self.assertNotIn("simd_scalar_batching", self.ids(result))
                self.assertTrue(result["blockers"])

    def test_structural_batching_requires_structurals_outside_strings(self):
        self.input.write_text('"' + "{}[],:" * 20 + '"')
        self.assertNotIn("simd_scalar_batching", self.ids(self.run_review(workload_domain="json-structurals")))
        self.input.write_text('[1, 2, 3, 4]')
        result = self.run_review(workload_domain="json-structurals")
        self.assertIn("simd_scalar_batching", self.ids(result))
        self.assertEqual(result["workload_metrics"]["structural_bytes"], 5)

    def test_workload_is_rescanned_not_trusted_as_a_cached_report(self):
        first = self.run_review()
        self.input.write_text("")
        second = self.run_review()
        self.assertIn("simd_scalar_batching", self.ids(first))
        self.assertFalse(second["recommendations"])
        self.assertNotEqual(first["provenance"]["workload"]["workload"]["sha256"],
                            second["provenance"]["workload"]["workload"]["sha256"])

    def test_shuffle_and_reduction_require_hot_operations_and_raw_links(self):
        for instruction, expected in (("tbl v0.16b, {v1.16b}, v2.16b", "simd_vector_domain_shuffle"),
                                      ("addv b0, v1.16b", "simd_vector_reduction")):
            with self.subTest(instruction=instruction):
                self.simd, self.dep = self.reports([instruction, "b.ne 0x1000"])
                result = self.run_review()
                self.assertIn(expected, self.ids(result))
                self.assertEqual(result["recommendations"][0]["evidence"]["release_sites"][0]["object_address"], "0x1000")
                self.dep["dependencies"] = []
                self.dep["loop_carried_dependencies"] = []
                self.assertNotIn(expected, self.ids(self.run_review()))
                self.simd, self.dep = self.reports([instruction, "b.ne 0x1000"], weights={1: 20})
                self.assertNotIn(expected, self.ids(self.run_review()))

    def test_dispatch_requirements_are_isa_specific_not_cpu_model_proof(self):
        for cpu, expected in (("m1", "platform ARM feature"), ("intel_kabylake", "CPUID plus XGETBV")):
            with self.subTest(cpu=cpu):
                self.cpu = CPU_PROFILES[cpu]
                self.simd, self.dep = self.reports()
                result = self.run_review()
                self.assertIn(expected, result["recommendations"][0]["validation"]["dispatch"])
                self.assertIn("fallback", result["recommendations"][0]["validation"]["dispatch"])

    def test_arbitrary_telemetry_is_retained_without_guessed_domain_semantics(self):
        identity = {"path": "producer-asserted", "sha256": "a" * 64}
        self.input.write_text(json.dumps({"version": 1, "provenance": dict.fromkeys(("source", "workload", "artifact"), identity),
                                          "histograms": {"not_a_length": {"unit": "bytes", "bins": [{"value": 128, "count": 100}]}}}))
        result = self.run_review(workload_format="telemetry")
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertFalse(result["recommendations"])
        self.assertEqual(result["workload_report"]["provenance"]["identity_status"], "producer_asserted")
        self.assertIn("Generic telemetry", " ".join(result["blockers"]))
        self.assertFalse(result["workload_report"]["release_correspondence"])

    def test_profile_change_between_reports_blocks_join(self):
        def changed(*args):
            self.profile.write_text('{"changed": true}')
            return self.dep
        with patch.object(review.simd_report, "analyze_simd_profile", return_value=self.simd), \
                patch.object(review.dependencies, "analyze_dependencies", side_effect=changed):
            result = review.review_simd(self.profile, "target", "source.c", self.cpu, workload_path=self.input)
        self.assertFalse(result["available"])
        self.assertIn("Profile changed", result["unavailable_reason"])
        self.assertFalse(result["recommendations"])

    def test_invalid_workload_and_invalid_options_fail_closed(self):
        for kwargs in ({"workload_format": "cached"}, {"workload_domain": "guessed"}):
            result = self.run_review(**kwargs)
            self.assertFalse(result["available"])
            self.assertFalse(result["recommendations"])
        self.input.unlink()
        result = self.run_review()
        self.assertFalse(result["available"])
        self.assertEqual(result["simd_report"], self.simd)


class ReleaseIdentityReviewTests(unittest.TestCase):
    # Exercise the real SIMD loader's UUID/hash/DWARF checks; no decoder is
    # fabricated for these tests. The dependency prerequisite is unavailable.
    setUp = fixtures.ReleaseDiagnosticsTests.setUp
    artifact = fixtures.ReleaseDiagnosticsTests.artifact
    save = fixtures.ReleaseDiagnosticsTests.save
    run_tool = fixtures.ReleaseDiagnosticsTests.run_tool

    def test_forged_saved_instruction_or_frame_cannot_supply_release_evidence(self):
        for field in ("instruction", "source"):
            with self.subTest(field=field):
                artifact = self.artifact("forged-" + field, ["add x0, x0, #1", "b.ne 0x{start:x}"])
                document = json.loads(artifact["profile"].read_text())
                site = document["sampled_code"]["sites"][0]
                if field == "instruction":
                    site["instruction"] = "add v0.16b, v1.16b, v2.16b"
                else:
                    site["inline_frames"][0]["function"] = "forged"
                artifact["profile"].write_text(json.dumps(document))
                data = self.directory / "data.json"
                data.write_text('["a", "b"]')
                with patch.object(review.dependencies, "analyze_dependencies", return_value={"available": False, "unavailable_reason": "decoder unavailable"}):
                    result = review.review_simd(artifact["profile"], "inner", self.source, CPU_PROFILES["m1"],
                                               workload_path=data, workload_domain="json-strings")
                self.assertFalse(result["available"])
                self.assertFalse(result["simd_report"]["available"])
                self.assertFalse(result["recommendations"])
                self.assertTrue(result["simd_report"]["unavailable_reason"])

    def test_modified_release_artifact_cannot_supply_recommendations(self):
        artifact = self.artifact("modified", ["add x0, x0, #1", "b.ne 0x{start:x}"])
        with artifact["binary"].open("ab") as stream:
            stream.write(b"changed")
        data = self.directory / "data.json"
        data.write_text('["abcdefghijklmnop"]')
        with patch.object(review.dependencies, "analyze_dependencies", return_value={"available": False, "unavailable_reason": "decoder unavailable"}):
            result = review.review_simd(artifact["profile"], "inner", self.source, CPU_PROFILES["m1"], workload_path=data)
        self.assertFalse(result["available"])
        self.assertIn("SHA256 mismatch", result["simd_report"]["unavailable_reason"])
        self.assertFalse(result["recommendations"])


if __name__ == "__main__":
    unittest.main()
