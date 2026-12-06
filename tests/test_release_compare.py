"""Verified release comparison and separate helper evidence regressions."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import uuid

from cpu_xray import ir_asm_analyzer as analyzer
from cpu_xray import release_compare as diagnostics
from cpu_xray import sampled_code as sampled


class ReleaseDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name).resolve()
        self.source = self.directory / "codec.c"
        self.source.write_text("/* Current source is not release correspondence evidence. */\n")
        self.artifacts = {}
        finder = patch.object(analyzer, "_find_llvm_tool", side_effect=lambda name: "/mock/" + name)
        local_finder = patch.object(diagnostics, "_find_llvm_tool", side_effect=lambda name: "/mock/" + name)
        runner = patch.object(sampled.subprocess, "run", side_effect=self.run_tool)
        for mock in (finder, local_finder, runner):
            mock.start()
            self.addCleanup(mock.stop)

    def artifact(self, name, instructions, *, relocation=0, helper=None, nested=None,
                 weights=None, frames=None, architecture="arm64", dwarf_bounds=False):
        text = 0x100000000 + relocation
        start = text + 0x1000
        load = 0x104000000 + relocation
        image_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, name)).upper()
        binary = self.directory / name
        debug = self.directory / (name + ".dwarf")
        cpu, subtype = {"arm64": (0x0100000C, 0), "x86_64": (0x01000007, 3)}[architecture]
        identity = struct.pack("<II", 0x1B, 24) + uuid.UUID(image_uuid).bytes
        section = struct.pack("<16s16sQQIIIIIIII", b"__text", b"__TEXT", start, 0xC0,
                              0x1000, 2, 0, 0, 0x80000400, 0, 0, 0)
        segment = struct.pack("<II16sQQQQiiII", 0x19, 72 + len(section), b"__TEXT",
                              text, 0x2000, 0, 0x2000, 5, 5, 1, 0) + section
        commands = segment + identity
        if not dwarf_bounds:
            commands += struct.pack("<IIII", 0x26, 16, 0x1F00, 5)
        header = struct.pack("<8I", 0xFEEDFACF, cpu, subtype, 2, 2 if dwarf_bounds else 3, len(commands), 0, 0)
        binary.write_bytes((header + commands).ljust(0x1F00, b"\0") + b"\x80\x20\x40\x40\0")
        debug.write_bytes(struct.pack("<8I", 0xFEEDFACF, cpu, subtype, 10, 1, len(identity), 0, 0) + identity)
        groups = [instructions, helper or ["ret"], nested or ["ret"]]
        expanded = []
        for group in groups:
            expanded.extend([item.format(start=start, helper=start + 64, nested=start + 128) for item in group]
                            + ["ret"] * (16 - len(group)))
        artifact = {"binary": binary, "debug": debug, "start": start, "load": load, "text": text,
                    "uuid": image_uuid, "architecture": architecture, "instructions": expanded,
                    "frames": frames or {}, "weights": weights or {0: 40.0}, "omitted": set(),
                    "symbols": {0: "release_outer", 64: "helper", 128: "nested"}}
        self.artifacts[str(binary)] = artifact
        self.artifacts[str(debug)] = artifact
        self.save(artifact)
        return artifact

    def save(self, artifact):
        report = sampled.resolve_sampled_code(
            artifact["binary"], {artifact["load"] + 0x1000 + offset: weight for offset, weight in artifact["weights"].items()},
            runtime_load_address=artifact["load"], image_uuid=artifact["uuid"], architecture=artifact["architecture"],
            total_sample_weight=100.0, debug_file=artifact["debug"])
        self.assertTrue(report.available, report.unavailable_reason)
        profile = artifact["binary"].with_suffix(".json")
        profile.write_text(json.dumps({"mode": "xctrace:instructions", "total_weight": 100.0, "sampled_code": report.to_dict()}))
        artifact["profile"] = profile

    def run_tool(self, command, **kwargs):
        if command[0].endswith("llvm-dwarfdump"):
            artifact = self.artifacts[command[-1]]
            start = artifact["start"]
            text = "\n".join(
                f"0x{i * 32:08x}: DW_TAG_subprogram\n"
                f"              DW_AT_low_pc [DW_FORM_addr] (0x{start + i * 64:x})\n"
                f"              DW_AT_high_pc [DW_FORM_addr] (0x{start + (i + 1) * 64:x})\n"
                for i in range(3) if i * 64 not in artifact.get("missing_dwarf_bounds", set())
            )
            return subprocess.CompletedProcess(command, 0, text, "")
        if command[0].endswith("llvm-objdump"):
            artifact = self.artifacts[command[-1]]
            raw = "--no-show-raw-insn" not in command
            encoding = "d503201f " if artifact["architecture"] == "arm64" else "90 90 90 90 "
            lines = ["Disassembly of section __TEXT,__text:"]
            for index, instruction in enumerate(artifact["instructions"]):
                offset = index * 4
                address = artifact["start"] + offset
                if offset in artifact["symbols"]:
                    lines.append(f"{address:x} <{artifact['symbols'][offset]}>:")
                if offset not in artifact["omitted"]:
                    lines.append(f"{address:x}: {encoding if raw else ''}{instruction}")
            return subprocess.CompletedProcess(command, 0, "\n".join(lines), "")
        artifact = self.artifacts[next(item[6:] for item in command if item.startswith("--obj="))]
        records = []
        for address in kwargs["input"].splitlines():
            offset = int(address, 16) - artifact["start"]
            name = "inner" if offset < 64 else "helper" if offset < 128 else "nested"
            frames = artifact["frames"].get(offset, [{"FunctionName": name, "FileName": str(self.source), "Line": 10, "Column": 2}])
            records.append({"Address": address, "Symbol": frames})
        return subprocess.CompletedProcess(command, 0, "\n".join(json.dumps(record) for record in reversed(records)), "")

    def compare(self, baseline, candidate, isa="aarch64"):
        return diagnostics.compare_release_profiles(baseline["profile"], candidate["profile"], "inner", self.source, isa)

    def helpers(self, artifact, isa="aarch64"):
        return diagnostics.analyze_blocking_helpers(artifact["profile"], "inner", self.source, isa)

    def test_relocated_identical_instructions_align_by_dwarf_not_address(self):
        code = ["add x0, x0, #1", "b.ne 0x{start:x}", "ret"]
        baseline = self.artifact("baseline", code)
        candidate = self.artifact("candidate", code, relocation=0x200000)
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertNotEqual(result["baseline"]["coverage"]["function_start"], result["candidate"]["coverage"]["function_start"])
        self.assertEqual(result["readable_diff"], [])
        self.assertTrue(all(change["operation"] == "equal" for region in result["aligned_regions"] for change in region["instruction_diff"]))
        self.assertEqual(result["baseline"]["alignment_coverage"]["matched_sample_weight"], 40)
        self.assertFalse(result["register_dependencies"]["available"])
        json.dumps(result)

    def test_dwarf_bounded_release_comparison_preserves_exact_helpers(self):
        code = ["bl 0x{helper:x}", "b.ne 0x{start:x}", "ret"]
        baseline = self.artifact("dwarf_base", code, dwarf_bounds=True)
        candidate = self.artifact("dwarf_candidate", code, relocation=0x200000,
                                  dwarf_bounds=True)
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["readable_diff"], [])
        call = result["baseline"]["instructions"][0]
        self.assertTrue(call["target_comparison_available"])
        self.assertIn("native-entry:helper", call["comparison_text"])
        helper_report = self.helpers(baseline)
        self.assertTrue(helper_report["available"], helper_report["unavailable_reason"])

    def test_branch_stack_simd_copy_changes_retain_full_evidence(self):
        baseline = self.artifact("baseline", ["ldr q0, [x1]", "str q0, [sp, #16]", "b.ne 0x{start:x}"])
        candidate = self.artifact("candidate", ["fadd v0.4s, v1.4s, v2.4s", "add x0, x0, #1", "cbnz x0, 0x{start:x}"])
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        changes = result["aligned_regions"][0]["static_count_changes"]
        self.assertEqual(changes["stack_memory"], -1)
        self.assertEqual(changes["copy_related"], -2)
        self.assertEqual(changes["simd"], -1)
        self.assertEqual(changes["branch"], 0)
        self.assertTrue(any("cbnz" in line for line in result["readable_diff"]))
        simd_math = result["candidate"]["instructions"][0]
        self.assertIn("simd", simd_math["categories"])
        self.assertNotIn("copy_related", simd_math["categories"])
        self.assertTrue(result["baseline"]["coverage"]["complete_disassembly"])

    def test_exact_call_target_change_is_visible(self):
        baseline = self.artifact("baseline", ["bl 0x{helper:x}", "b.ne 0x{start:x}"])
        candidate = self.artifact("candidate", ["bl 0x{nested:x}", "b.ne 0x{start:x}"])
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["baseline"]["static_summary"]["call"], 1)
        self.assertTrue(result["readable_diff"])

    def test_no_comparable_identity_does_not_guess_line_correspondence(self):
        baseline = self.artifact("baseline", ["add x0, x0, #1", "b.ne 0x{start:x}"])
        changed = {offset: [{"FunctionName": "inner", "FileName": str(self.source), "Line": 11, "Column": 2}]
                   for offset in range(0, 64, 4)}
        candidate = self.artifact("candidate", ["add x0, x0, #1", "b.ne 0x{start:x}"], frames=changed)
        result = self.compare(baseline, candidate)
        self.assertFalse(result["available"])
        self.assertIn("No comparable", result["unavailable_reason"])
        self.assertEqual(result["aligned_regions"], [])
        self.assertEqual(result["baseline"]["alignment_coverage"]["matched_instructions"], 0)
        self.assertEqual(result["candidate"]["unmatched_regions"], [0])
        self.assertEqual(len(result["candidate"]["instructions"]), 16)

    def test_missing_dwarf_and_repeated_regions_are_preserved_unmatched(self):
        frames = {4: [], 12: [{"FunctionName": "inner", "FileName": str(self.source), "Line": 12, "Column": 1}]}
        baseline = self.artifact("baseline", ["add x0, x0, #1", "nop", "b.ne 0x{start:x}"], frames=frames)
        candidate = self.artifact("candidate", ["add x0, x0, #1", "nop", "b.ne 0x{start:x}"], frames=frames)
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["baseline"]["alignment_coverage"]["matched_instructions"], 1)
        self.assertEqual(result["baseline"]["alignment_coverage"]["matched_sample_weight"], 0)
        self.assertEqual(len(result["baseline"]["unmatched_regions"]), 4)
        self.assertFalse(result["baseline"]["instructions"][1]["alignment_eligible"])

    def test_identity_mismatch_rejects_both_features(self):
        for field in ("binary", "debug"):
            with self.subTest(field=field):
                baseline = self.artifact("baseline_" + field, ["bl 0x{helper:x}", "b.ne 0x{start:x}"])
                candidate = self.artifact("candidate_" + field, ["add x0, x0, #1", "b.ne 0x{start:x}"])
                baseline[field].write_bytes(baseline[field].read_bytes() + b"changed")
                for result in (self.compare(baseline, candidate), self.helpers(baseline)):
                    self.assertFalse(result["available"])
                    self.assertIn("mismatch", result["unavailable_reason"])

    def test_forged_saved_dwarf_and_wrong_isa_are_rejected(self):
        artifact = self.artifact("release", ["bl 0x{helper:x}", "b.ne 0x{start:x}"])
        self.assertFalse(self.helpers(artifact, "x86_64")["available"])
        document = json.loads(artifact["profile"].read_text())
        document["sampled_code"]["sites"][0]["inline_frames"][0]["line"] = 999
        artifact["profile"].write_text(json.dumps(document))
        result = self.helpers(artifact)
        self.assertFalse(result["available"])
        self.assertIn("stale or inconsistent", result["unavailable_reason"])

    def test_artifact_and_profile_rechecked_after_extra_reads(self):
        for field in ("binary", "debug", "profile"):
            with self.subTest(field=field):
                baseline = self.artifact("baseline_" + field, ["add x0, x0, #1", "b.ne 0x{start:x}"])
                candidate = self.artifact("candidate_" + field, ["add x0, x0, #1", "b.ne 0x{start:x}"])
                original = diagnostics._frames
                def mutate(artifact, body):
                    result = original(artifact, body)
                    if artifact.profile == candidate["profile"]:
                        baseline[field].write_bytes(baseline[field].read_bytes() + b" ")
                    return result
                with patch.object(diagnostics, "_frames", side_effect=mutate):
                    result = self.compare(baseline, candidate)
                self.assertFalse(result["available"])
                self.assertIn("changed during release analysis", result["unavailable_reason"])
                self.assertNotIn("baseline", result)

    def test_helper_own_samples_are_not_caller_heat_and_duplicates_collapse(self):
        artifact = self.artifact("release", ["bl 0x{helper:x}", "bl 0x{helper:x}", "b.ne 0x{start:x}"],
                                 helper=["ldr q0, [x1]", "str q0, [x2]", "ret"], weights={0: 70, 64: 7, 68: 3})
        result = self.helpers(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(len(result["helpers"]), 1)
        helper = result["helpers"][0]
        self.assertEqual(len(helper["call_sites"]), 2)
        self.assertEqual(helper["own_sample_weight"], 10)
        self.assertEqual(helper["own_workload_sample_pct"], 10)
        self.assertEqual(result["provenance"]["selected_sample_weight"], 70)
        self.assertEqual(helper["static_summary"]["copy_related"], 2)
        self.assertEqual(helper["instructions"][0]["instruction"], "ldr q0, [x1]")
        self.assertEqual(len(helper["coverage"]["sampled_pcs"]), 2)
        json.dumps(result)

    def test_unsampled_helper_and_nested_recursive_calls_do_not_expand(self):
        artifact = self.artifact("release", ["bl 0x{helper:x}", "b.ne 0x{start:x}"],
                                 helper=["bl 0x{nested:x}", "bl 0x{helper:x}", "blr x8", "ret"],
                                 nested=["bl 0x{helper:x}", "ret"])
        result = self.helpers(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(len(result["helpers"]), 1)
        helper = result["helpers"][0]
        self.assertFalse(helper["own_samples_present"])
        self.assertEqual(helper["own_sample_weight"], 0)
        self.assertEqual(len(helper["nested_calls"]), 3)
        self.assertTrue(helper["nested_calls"][1]["recursive_self_call"])
        self.assertTrue(all(not call["expanded"] for call in helper["nested_calls"]))
        self.assertFalse(helper["nested_calls"][2]["available"])

    def test_indirect_interior_and_missing_native_bounds_stay_unavailable(self):
        artifact = self.artifact("release", ["blr x8", "bl 0x{helper:x}", "bl 0x{nested:x}", "b.ne 0x{start:x}"],
                                 helper=["nop", "ret"])
        # A symbol inside a native function is not a new function boundary.
        artifact["instructions"][1] = f"bl 0x{artifact['start'] + 68:x}"
        artifact["symbols"][68] = "interior_label"
        del artifact["symbols"][128]
        self.save(artifact)
        result = self.helpers(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["helpers"], [])
        self.assertEqual(len(result["unavailable_calls"]), 3)
        self.assertTrue(all(call["target_symbol"] is None for call in result["unavailable_calls"]))

    def test_undecoded_target_is_not_a_helper_and_gaps_have_coverage(self):
        artifact = self.artifact("release", ["bl 0x{helper:x}", "bl 0x{nested:x}", "b.ne 0x{start:x}"])
        artifact["omitted"] = {68, 128}
        self.save(artifact)
        result = self.helpers(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(len(result["helpers"]), 1)
        self.assertFalse(result["helpers"][0]["coverage"]["complete_disassembly"])
        self.assertEqual(result["helpers"][0]["coverage"]["decoded_bytes"], 60)
        self.assertEqual(len(result["unavailable_calls"]), 1)

    def test_no_call_cycle_is_available_with_no_helpers(self):
        artifact = self.artifact("release", ["add x0, x0, #1", "b.ne 0x{start:x}"])
        result = self.helpers(artifact)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["helpers"], [])
        self.assertEqual(result["call_sites"], [])

    def test_x86_stack_string_copy_and_simd_math_are_distinct(self):
        artifact = self.artifact("release", ["callq 0x{helper:x}", "jne 0x{start:x}"], architecture="x86_64",
                                 helper=["pushq %rbx", "movdqu (%rdi), %xmm0", "vaddps %ymm0, %ymm1, %ymm2", "rep movsb", "retq"])
        result = self.helpers(artifact, "x86_64")
        self.assertTrue(result["available"], result["unavailable_reason"])
        summary = result["helpers"][0]["static_summary"]
        self.assertEqual(summary["stack_memory"], 1)
        self.assertEqual(summary["simd"], 2)
        self.assertEqual(summary["copy_related"], 3)
        self.assertNotIn("copy_related", result["helpers"][0]["instructions"][2]["categories"])

    def test_x86_stack_arithmetic_is_not_a_copy_and_lea_is_not_memory_traffic(self):
        artifact = self.artifact("release", ["callq 0x{helper:x}", "jne 0x{start:x}"], architecture="x86_64",
                                 helper=["addq $1, 8(%rsp)", "leaq 8(%rsp), %rax", "retq"])
        result = self.helpers(artifact, "x86_64")
        self.assertTrue(result["available"], result["unavailable_reason"])
        instructions = result["helpers"][0]["instructions"]
        self.assertIn("stack_memory", instructions[0]["categories"])
        self.assertNotIn("copy_related", instructions[0]["categories"])
        self.assertNotIn("stack_memory", instructions[1]["categories"])

    def test_equal_unresolved_target_numbers_do_not_prove_equal_call_identity(self):
        code = ["bl 0x999999999", "b.ne 0x{start:x}"]
        baseline = self.artifact("baseline", code)
        candidate = self.artifact("candidate", code)
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertFalse(result["baseline"]["instructions"][0]["target_comparison_available"])
        changes = result["aligned_regions"][0]["instruction_diff"]
        self.assertTrue(any(change["operation"] == "unavailable_target_identity" for change in changes))
        self.assertEqual(result["readable_diff"], [])
        self.assertEqual(result["readable_diff_total_lines"], 0)
        self.assertTrue(result["comparison_warnings"])

    def test_helper_identity_rechecked_after_body_reads(self):
        artifact = self.artifact("release", ["bl 0x{helper:x}", "b.ne 0x{start:x}"])
        original = diagnostics._coverage
        def mutate(*args):
            result = original(*args)
            artifact["debug"].write_bytes(artifact["debug"].read_bytes() + b"changed")
            return result
        with patch.object(diagnostics, "_coverage", side_effect=mutate):
            result = self.helpers(artifact)
        self.assertFalse(result["available"])
        self.assertIn("changed during release analysis", result["unavailable_reason"])
        self.assertEqual(result["helpers"], [])

    def test_readable_diff_bounded_but_machine_instruction_not_truncated(self):
        instruction = "add x0, x0, #" + "1" * 300
        baseline = self.artifact("baseline", ["add x0, x0, #1", "b.ne 0x{start:x}"])
        candidate = self.artifact("candidate", [instruction, "b.ne 0x{start:x}"])
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertTrue(all(len(line) <= 240 for line in result["readable_diff"]))
        self.assertEqual(result["candidate"]["instructions"][0]["instruction"], instruction)

    def test_shifted_outer_callsite_preserves_inner_alignment_and_full_evidence(self):
        def frames(outer_line):
            return {offset: [
                {"FunctionName": "inner", "FileName": str(self.source), "Line": 10, "Column": 2},
                {"FunctionName": "caller", "FileName": str(self.source), "Line": outer_line, "Column": 1},
            ] for offset in range(0, 64, 4)}
        code = ["add x0, x0, #1", "b.ne 0x{start:x}"]
        baseline = self.artifact("baseline", code, frames=frames(912))
        candidate = self.artifact("candidate", code, relocation=0x200000, frames=frames(914))
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["baseline"]["alignment_coverage"]["matched_instructions"], 16)
        self.assertEqual(result["baseline"]["alignment_coverage"]["matched_sample_weight"], 40)
        self.assertEqual(result["readable_diff"], [])
        self.assertEqual(result["baseline"]["instructions"][0]["inline_frames"][1]["line"], 912)
        self.assertEqual(result["candidate"]["instructions"][0]["inline_frames"][1]["line"], 914)
        self.assertIn("not asserted", result["outer_callsite_equivalence"])

    def test_different_inline_ancestry_does_not_align_same_inner_location(self):
        def frames(caller):
            return {offset: [
                {"FunctionName": "inner", "FileName": str(self.source), "Line": 10, "Column": 2},
                {"FunctionName": caller, "FileName": str(self.source), "Line": 90, "Column": 1},
            ] for offset in range(0, 64, 4)}
        code = ["add x0, x0, #1", "b.ne 0x{start:x}"]
        baseline = self.artifact("baseline", code, frames=frames("caller_one"))
        candidate = self.artifact("candidate", code, frames=frames("caller_two"))
        result = self.compare(baseline, candidate)
        self.assertFalse(result["available"])
        self.assertEqual(result["aligned_regions"], [])

    def test_adjacent_distinct_outer_callsites_remain_ambiguous(self):
        def frames(shift):
            return {offset: [
                {"FunctionName": "inner", "FileName": str(self.source), "Line": 10, "Column": 2},
                {"FunctionName": "caller", "FileName": str(self.source),
                 "Line": (90 if offset < 8 else 92) + shift, "Column": 1},
            ] for offset in range(0, 64, 4)}
        code = ["add x0, x0, #1", "b.ne 0x{start:x}"]
        baseline = self.artifact("baseline", code, frames=frames(0))
        candidate = self.artifact("candidate", code, frames=frames(2))
        result = self.compare(baseline, candidate)
        self.assertFalse(result["available"])
        self.assertEqual(result["aligned_regions"], [])
        self.assertEqual(result["baseline"]["unmatched_regions"], [0, 1])
        self.assertEqual(result["candidate"]["unmatched_regions"], [0, 1])

    def test_decode_gaps_split_same_source_identity_into_ambiguous_regions(self):
        code = ["add x0, x0, #1", "b.ne 0x{start:x}"]
        baseline = self.artifact("baseline", code)
        candidate = self.artifact("candidate", code)
        for artifact in (baseline, candidate):
            artifact["omitted"] = {8}
            self.save(artifact)
        result = self.compare(baseline, candidate)
        self.assertFalse(result["available"])
        self.assertEqual(result["baseline"]["unmatched_regions"], [0, 1])
        self.assertFalse(result["baseline"]["coverage"]["complete_disassembly"])

    def test_repeated_native_names_do_not_hide_changed_external_call_target(self):
        baseline = self.artifact("baseline", ["bl 0x{helper:x}", "b.ne 0x{start:x}"])
        candidate = self.artifact("candidate", ["bl 0x{nested:x}", "b.ne 0x{start:x}"])
        for artifact in (baseline, candidate):
            artifact["symbols"][128] = "helper"
            self.save(artifact)
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertFalse(result["baseline"]["instructions"][0]["target_comparison_available"])
        self.assertTrue(any(change["operation"] == "unavailable_target_identity"
                            for region in result["aligned_regions"] for change in region["instruction_diff"]))

    def test_partial_dwarf_bounds_do_not_hide_duplicate_native_names(self):
        baseline = self.artifact("partial-base", ["bl 0x{helper:x}", "b.ne 0x{start:x}"],
                                 dwarf_bounds=True)
        candidate = self.artifact("partial-candidate", ["bl 0x{nested:x}", "b.ne 0x{start:x}"],
                                  dwarf_bounds=True, relocation=0x200000)
        for artifact, omitted in ((baseline, 128), (candidate, 64)):
            artifact["symbols"][128] = "helper"
            artifact["missing_dwarf_bounds"] = {omitted}
            self.save(artifact)
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        for side in ("baseline", "candidate"):
            self.assertFalse(result[side]["instructions"][0]["target_comparison_available"])
        self.assertTrue(any(change["operation"] == "unavailable_target_identity"
                            for region in result["aligned_regions"] for change in region["instruction_diff"]))

    def test_identical_indirect_calls_do_not_claim_equal_target_identity(self):
        for architecture, isa, call, branch in (
            ("arm64", "aarch64", "blr x8", "b.ne 0x{start:x}"),
            ("x86_64", "x86_64", "callq *%rax", "jne 0x{start:x}"),
        ):
            with self.subTest(architecture=architecture):
                baseline = self.artifact("baseline-" + architecture, [call, branch],
                                         architecture=architecture)
                candidate = self.artifact("candidate-" + architecture, [call, branch],
                                          architecture=architecture, relocation=0x200000)
                result = self.compare(baseline, candidate, isa)
                self.assertTrue(result["available"], result["unavailable_reason"])
                for side in ("baseline", "candidate"):
                    self.assertFalse(result[side]["instructions"][0]["target_comparison_available"])
                self.assertTrue(any(change["operation"] == "unavailable_target_identity"
                                    for region in result["aligned_regions"]
                                    for change in region["instruction_diff"]))
                self.assertEqual(result["readable_diff"], [])
                self.assertTrue(result["comparison_warnings"])

    def test_native_entry_does_not_bypass_ambiguous_local_dwarf_target(self):
        frames = {4: [{"FunctionName": "inner", "FileName": str(self.source), "Line": 12, "Column": 1}]}
        code = ["add x0, x0, #1", "b.ne 0x{start:x}"]
        baseline = self.artifact("baseline", code, frames=frames)
        candidate = self.artifact("candidate", code, frames=frames)
        result = self.compare(baseline, candidate)
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertFalse(result["baseline"]["instructions"][1]["target_comparison_available"])

    def test_x86_popcnt_and_stack_register_destinations_are_not_stack_transfers(self):
        artifact = self.artifact("release", ["callq 0x{helper:x}", "jne 0x{start:x}"], architecture="x86_64",
                                 helper=["popcntq %rax, %rbx", "movq (%rax), %rsp", "addq %rsp, (%rax)",
                                         "pushfq", "retq"])
        result = self.helpers(artifact, "x86_64")
        self.assertTrue(result["available"], result["unavailable_reason"])
        instructions = result["helpers"][0]["instructions"]
        for instruction in instructions[:3]:
            self.assertNotIn("stack_memory", instruction["categories"])
        self.assertNotIn("memory_transfer", instructions[0]["categories"])
        self.assertNotIn("copy_related", instructions[0]["categories"])
        self.assertIn("stack_memory", instructions[3]["categories"])

    def test_saved_unverified_caller_evidence_is_not_republished(self):
        artifact = self.artifact("release", ["bl 0x{helper:x}", "b.ne 0x{start:x}"],
                                 weights={0: 70, 64: 7})
        document = json.loads(artifact["profile"].read_text())
        for site in document["sampled_code"]["sites"]:
            site["native_symbol"] = "forged symbol"
            site["source_status"] = "forged source status"
            site["extra"] = "unverified extension"
            for frame in site["inline_frames"]:
                frame["extra"] = "unverified inline extension"
            for item in site["context"]:
                item["extra"] = "unverified context extension"
            site["caller_contexts"] = [{
                "sample_weight": site["sample_weight"], "sample_pct": site["sample_pct"],
                "instruction": "forged caller instruction", "callsite_address": "0x1234",
                "inline_frames": [{"function": "forged caller", "file": str(self.source), "line": 999, "column": 0}],
            }]
        artifact["profile"].write_text(json.dumps(document))
        helper_result = self.helpers(artifact)
        comparison = self.compare(artifact, artifact)
        self.assertTrue(helper_result["available"], helper_result["unavailable_reason"])
        self.assertTrue(comparison["available"], comparison["unavailable_reason"])
        helper = helper_result["helpers"][0]
        self.assertEqual(helper["own_sample_weight"], 7)
        for coverage in (helper["coverage"], comparison["baseline"]["coverage"], comparison["candidate"]["coverage"]):
            for site in coverage["sampled_pcs"]:
                self.assertNotIn("caller_contexts", site)
                self.assertNotIn("native_symbol", site)
                self.assertNotIn("source_status", site)
                self.assertNotIn("extra", site)
                self.assertTrue(all("extra" not in frame for frame in site["inline_frames"]))
                self.assertTrue(all("extra" not in item for item in site["context"]))
                self.assertTrue(site["instruction"])
                self.assertTrue(site["inline_frames"])


if __name__ == "__main__":
    unittest.main()
