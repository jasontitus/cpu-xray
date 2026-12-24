"""Retained-release identity and sample-weighted CFG selection regressions."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import uuid

from cpu_xray import ir_asm_analyzer as analyzer
from cpu_xray import sampled_code as sampled
from cpu_xray import sampled_mca


IMAGE_UUID = "AD0C3029-8C77-3D77-A4BD-9430E4BE44FD"
TEXT = 0x100000000
LOAD = 0x10404C000
START = TEXT + 0x1000
RUNTIME = LOAD + 0x1000


def macho_bytes(architecture="arm64", image_uuid=IMAGE_UUID, *, debug=False):
    cpu, subtype = {"arm64": (0x0100000C, 0), "x86_64": (0x01000007, 3)}[architecture]
    identity = struct.pack("<II", 0x1B, 24) + uuid.UUID(image_uuid).bytes
    if debug:
        return struct.pack("<8I", 0xFEEDFACF, cpu, subtype, 10, 1, len(identity), 0, 0) + identity
    section = struct.pack("<16s16sQQIIIIIIII", b"__text", b"__TEXT", START, 0x100,
                          0x1000, 2, 0, 0, 0x80000400, 0, 0, 0)
    segment = struct.pack("<II16sQQQQiiII", 0x19, 72 + len(section), b"__TEXT",
                          TEXT, 0x2000, 0, 0x2000, 5, 5, 1, 0) + section
    commands = segment + identity + struct.pack("<IIII", 0x26, 16, 0x1F00, 4)
    header = struct.pack("<8I", 0xFEEDFACF, cpu, subtype, 2, 3, len(commands), 0, 0)
    contents = (header + commands).ljust(0x1000, b"\0") + b"\x1f\x20\x03\xd5" * 64
    return contents.ljust(0x1F00, b"\0") + b"\x80\x20\x40\0"


class SampledRegionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name).resolve()
        self.binary = self.directory / "release"
        self.binary.write_bytes(macho_bytes())
        self.debug = self.directory / "release.dwarf"
        self.debug.write_bytes(macho_bytes(debug=True))
        self.source = self.directory / "codec.c"
        self.source.write_text("int inner(void) { return 0; }\n")
        self.profile = self.directory / "profile.json"
        self.instructions = ["add x0, x0, #1", f"b.ne 0x{START:x}", "ret"]
        self.weights = {0: 30.0}
        self.frames = [{"FunctionName": "inner", "FileName": str(self.source), "Line": 42, "Column": 3},
                       {"FunctionName": "release_outer", "FileName": str(self.source), "Line": 90, "Column": 1}]
        self.omitted = set()
        self.duplicate_disassembly = False
        self.next_instructions = ["ret"]
        self.architecture = "arm64"
        finder = patch.object(analyzer, "_find_llvm_tool", side_effect=lambda name: f"/mock/{name}" if name in ("llvm-objdump", "llvm-symbolizer") else None)
        runner = patch.object(sampled.subprocess, "run", side_effect=self.run_tool)
        finder.start()
        runner.start()
        self.addCleanup(finder.stop)
        self.addCleanup(runner.stop)

    def run_tool(self, command, **kwargs):
        if command[0].endswith("llvm-objdump"):
            raw = "--no-show-raw-insn" not in command
            encoding = "d503201f " if self.architecture == "arm64" else "90 90 90 90 "
            lines = ["Disassembly of section __TEXT,__text:", f"{START:x} <release_outer>:"]
            for index, instruction in enumerate(self.instructions + ["ret"] * (16 - len(self.instructions))):
                if index not in self.omitted:
                    lines.append(f"{START + 4 * index:x}: {encoding if raw else ''}{instruction}")
            lines.append(f"{START + 64:x} <next_function>:")
            for index, instruction in enumerate(self.next_instructions):
                lines.append(f"{START + 64 + 4 * index:x}: {encoding if raw else ''}{instruction}")
            if raw and self.duplicate_disassembly:
                lines.append(f"{START:x}: {encoding}{self.instructions[0]}")
            return subprocess.CompletedProcess(command, 0, "\n".join(lines), "")
        records = [{"Address": address, "Symbol": self.frames}
                   for address in reversed(kwargs["input"].splitlines())]
        return subprocess.CompletedProcess(command, 0, "\n".join(map(json.dumps, records)), "")

    def save_profile(self):
        report = sampled.resolve_sampled_code(
            self.binary, {RUNTIME + 4 * index: weight for index, weight in self.weights.items()},
            runtime_load_address=LOAD, image_uuid=IMAGE_UUID, architecture=self.architecture,
            total_sample_weight=100.0, debug_file=self.debug)
        document = {"mode": "xctrace:instructions", "total_weight": 100.0, "sampled_code": report.to_dict()}
        self.profile.write_text(json.dumps(document))
        return document

    def select(self, **kwargs):
        return sampled_mca.select_sampled_region(self.profile, "inner", self.source, "aarch64", **kwargs)

    def replace_profile(self, document):
        self.profile.write_text(json.dumps(document))

    def test_inline_target_returns_native_function_and_exact_cycle(self):
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.matched_symbol, "release_outer")
        self.assertEqual(region.selection_method, "sampled_cfg_cycle")
        self.assertEqual(region.loop_insns, ["\tadd x0, x0, #1"])
        self.assertEqual(region.provenance["selected_addresses"], [hex(START), hex(START + 4)])
        self.assertEqual(region.provenance["selected_sample_weight"], 30)
        self.assertEqual(region.provenance["cycle_workload_coverage_pct"], 30)
        self.assertEqual(region.provenance["source_build_correspondence"], "unverified")
        self.assertIn("not a measured execution path", region.provenance["path_evidence"])
        self.assertEqual(len(region.asm_lines), 16)
        self.assertNotIn("next_function", "\n".join(region.asm_lines))

    def test_nested_template_annotations_preserve_mca_operands_and_cfg_targets(self):
        self.instructions = [
            "adrp x11, 0x10003e000 <table<outer<int>>::data+0x98c0>",
            "add x0, x0, #1",
            f"b.ne 0x{START:x} <kernel<vector<int>, 4>+0x10>",
            "ret",
        ]
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.loop_insns, ["\tadrp x11, #249856", "\tadd x0, x0, #1"])
        self.assertEqual(region.provenance["mca_pc_relative_relocations"][0]["original"], "adrp x11, 0x10003e000")
        self.assertEqual(region.provenance["selected_addresses"], [hex(START + 4 * i) for i in range(3)])

    def test_pc_relative_addresses_keep_negative_byte_and_page_displacements(self):
        self.instructions = [f"adr x0, 0x{START - 16:x}", f"adrp x1, 0x{TEXT:x}",
                             f"b.ne 0x{START:x}", "ret"]
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.loop_insns, ["\tadr x0, #-16", "\tadrp x1, #-4096"])

    def test_heat_not_instruction_count_selects_shorter_cycle(self):
        self.instructions = ["add x0, x0, #1", "mul x1, x1, x2", "eor x2, x2, x3",
                             f"b.ne 0x{START:x}", "add x4, x4, #1", f"b.ne 0x{START + 16:x}", "ret"]
        self.weights = {0: 10, 4: 60}
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.provenance["selected_addresses"], [hex(START + 16), hex(START + 20)])
        self.assertEqual(region.provenance["selected_sample_weight"], 60)

    def test_ambiguous_branch_paths_are_not_concatenated_or_double_counted(self):
        self.instructions = ["add x0, x0, #1", f"cbz x0, 0x{START + 20:x}", "add x1, x1, #1",
                             f"b 0x{START + 28:x}", "ret", "mul x2, x2, x3", f"b 0x{START + 28:x}",
                             "subs x4, x4, #1", f"b.ne 0x{START:x}", "ret"]
        self.weights = {2: 5, 5: 70, 7: 20}
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertIn(hex(START + 20), region.provenance["selected_addresses"])
        self.assertNotIn(hex(START + 8), region.provenance["selected_addresses"])
        self.assertEqual(region.provenance["selected_sample_weight"], 90)
        self.assertTrue(region.provenance["has_alternative_successors"])
        self.assertEqual(region.provenance["branch_edge_frequencies"], "unavailable")
        self.assertGreaterEqual(region.provenance["searches"][0]["unique_cycles_examined"], 2)

    def test_hot_cycle_calls_are_retained_instead_of_selecting_cold_call_free_loop(self):
        self.instructions = ["add x0, x0, #1", f"b.ne 0x{START:x}", "add x1, x1, #1",
                             f"bl 0x{START + 64:x}", f"b.ne 0x{START + 8:x}", "ret"]
        self.weights = {0: 5, 2: 70}
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.selection_method, "sampled_cfg_cycle_with_calls")
        self.assertIn(f"\tbl 0x{START + 64:x}", region.loop_insns)
        self.assertEqual(region.provenance["selected_sample_weight"], 70)
        self.assertFalse(region.provenance["rankable"])
        self.assertEqual(region.provenance["call_addresses"], [hex(START + 12)])
        self.assertEqual(region.provenance["call_sites"], [{
            "object_address": hex(START + 12), "instruction": f"bl 0x{START + 64:x}",
            "target_address": hex(START + 64), "target_symbol": "next_function",
        }])

    def test_indirect_calls_remain_unsupported_cost(self):
        self.instructions = ["add x0, x0, #1", "blr x8", f"b.ne 0x{START:x}", "ret"]
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.selection_method, "sampled_cfg_cycle_with_calls")
        self.assertIn("\tblr x8", region.loop_insns)
        self.assertEqual(region.provenance["call_sites"], [{
            "object_address": hex(START + 4), "instruction": "blr x8",
            "target_address": None, "target_symbol": None,
        }])

    def test_call_target_without_exact_symbol_is_not_named_after_nearby_function(self):
        self.next_instructions = ["nop", "ret"]
        self.instructions = [f"bl 0x{START + 68:x}", f"b.ne 0x{START:x}", "ret"]
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.provenance["call_sites"], [{
            "object_address": hex(START), "instruction": f"bl 0x{START + 68:x}",
            "target_address": hex(START + 68), "target_symbol": None,
        }])
        self.assertFalse(region.provenance["rankable"])

    def test_x86_call_evidence_distinguishes_direct_and_indirect_targets(self):
        self.architecture = "x86_64"
        self.binary.write_bytes(macho_bytes(self.architecture))
        self.debug.write_bytes(macho_bytes(self.architecture, debug=True))
        for instruction, target, symbol in (
            (f"callq 0x{START + 64:x} <misleading_annotation>", hex(START + 64), "next_function"),
            ("callq *%rax", None, None),
            ("callq *0x100001040(%rip)", None, None),
            ("notrack callq *%rax", None, None),
        ):
            with self.subTest(instruction=instruction):
                self.instructions = [instruction, f"jne 0x{START:x}", "retq"]
                self.save_profile()
                region = sampled_mca.select_sampled_region(self.profile, "inner", self.source, "x86_64")
                self.assertTrue(region.available, region.unavailable_reason)
                self.assertFalse(region.provenance["rankable"])
                self.assertEqual(region.provenance["call_sites"], [{
                    "object_address": hex(START), "instruction": instruction,
                    "target_address": target, "target_symbol": symbol,
                }])

    def test_symbol_without_decoded_target_instruction_remains_unresolved(self):
        self.next_instructions = ["<unknown>"]
        self.instructions = [f"bl 0x{START + 64:x}", f"b.ne 0x{START:x}", "ret"]
        self.save_profile()
        region = self.select()
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertFalse(region.provenance["rankable"])
        self.assertEqual(region.provenance["call_sites"], [{
            "object_address": hex(START), "instruction": f"bl 0x{START + 64:x}",
            "target_address": hex(START + 64), "target_symbol": None,
        }])

    def test_unmatched_function_or_source_has_no_native_symbol_fallback(self):
        self.save_profile()
        for name, source in (("missing", self.source), ("inner", self.directory / "other.c")):
            with self.subTest(name=name, source=source):
                region = sampled_mca.select_sampled_region(self.profile, name, source, "aarch64")
                self.assertFalse(region.available)
                self.assertIn("No sampled PCs match", region.unavailable_reason)

    def test_source_span_constrains_matching_inline_frame(self):
        self.save_profile()
        self.assertTrue(self.select(source_span=(40, 45)).available)
        region = self.select(source_span=(89, 91))
        self.assertFalse(region.available)
        self.assertIn("No sampled PCs match", region.unavailable_reason)

    def test_binary_hash_and_uuid_and_architecture_tampering_fail_closed(self):
        for change in ("hash", "uuid", "architecture"):
            with self.subTest(change=change):
                self.binary.write_bytes(macho_bytes())
                document = self.save_profile()
                if change == "hash":
                    self.binary.write_bytes(self.binary.read_bytes() + b"tampered")
                elif change == "uuid":
                    document["sampled_code"]["image_uuid"] = "00000000-0000-0000-0000-000000000000"
                    self.replace_profile(document)
                else:
                    self.binary.write_bytes(macho_bytes("x86_64"))
                    document["sampled_code"]["artifact_sha256"] = hashlib.sha256(self.binary.read_bytes()).hexdigest()
                    self.replace_profile(document)
                region = self.select()
                self.assertFalse(region.available)
                self.assertEqual(region.selection_method, "unavailable")
                self.assertFalse(region.loop_insns)

    def test_wrong_requested_isa_is_rejected(self):
        self.save_profile()
        region = sampled_mca.select_sampled_region(self.profile, "inner", self.source, "x86_64")
        self.assertFalse(region.available)
        self.assertIn("ISA", region.unavailable_reason)

    def test_debug_hash_or_uuid_mismatch_does_not_fall_back(self):
        self.save_profile()
        self.debug.write_bytes(self.debug.read_bytes() + b"changed")
        region = self.select()
        self.assertFalse(region.available)
        self.assertIn("DWARF artifact", region.unavailable_reason)
        self.debug.write_bytes(macho_bytes(image_uuid="00000000-0000-0000-0000-000000000000", debug=True))
        region = self.select()
        self.assertFalse(region.available)
        self.assertIn("debug artifact", region.unavailable_reason)

    def test_inline_identity_is_re_resolved_not_trusted_from_json(self):
        document = self.save_profile()
        document["sampled_code"]["sites"][0]["inline_frames"][0]["function"] = "forged"
        self.replace_profile(document)
        region = sampled_mca.select_sampled_region(self.profile, "forged", self.source, "aarch64")
        self.assertFalse(region.available)
        self.assertIn("DWARF inline identity", region.unavailable_reason)

    def test_aslr_instruction_and_boundary_inconsistency_are_rejected(self):
        for change in ("slide", "instruction", "boundary"):
            with self.subTest(change=change):
                document = self.save_profile()
                site = document["sampled_code"]["sites"][0]
                if change == "slide":
                    site["object_address"] = hex(START + 4)
                elif change == "instruction":
                    site["instruction"] = "mul x0, x0, x1"
                else:
                    site["object_address"] = hex(START + 1)
                    site["runtime_address"] = hex(RUNTIME + 1)
                self.replace_profile(document)
                region = self.select()
                self.assertFalse(region.available)
                self.assertFalse(region.loop_insns)

    def test_duplicate_pcs_and_duplicate_json_keys_are_rejected(self):
        document = self.save_profile()
        document["sampled_code"]["sites"].append(document["sampled_code"]["sites"][0])
        self.replace_profile(document)
        self.assertIn("Duplicate sampled PC", self.select().unavailable_reason)
        self.profile.write_text('{"mode":"xctrace:instructions","mode":"xctrace:instructions"}')
        self.assertIn("Duplicate JSON field", self.select().unavailable_reason)

    def test_negative_nonfinite_and_inconsistent_weights_are_rejected(self):
        for change in ("negative", "nan", "inf", "percentage", "mapped", "denominator"):
            with self.subTest(change=change):
                document = self.save_profile()
                report = document["sampled_code"]
                if change in ("negative", "nan", "inf"):
                    report["sites"][0]["sample_weight"] = {"negative": -1, "nan": float("nan"), "inf": float("inf")}[change]
                elif change == "percentage":
                    report["sites"][0]["sample_pct"] = 99
                elif change == "mapped":
                    report["mapped_sample_weight"] = 0
                else:
                    document["total_weight"] = 10
                self.replace_profile(document)
                self.assertFalse(self.select().available)

    def test_straight_line_and_unsampled_loops_have_no_fallback(self):
        for instructions, weights in ((["add x0, x0, #1", "ret"], {0: 30}),
                                      (["add x0, x0, #1", f"b.ne 0x{START:x}", "ret"], {2: 30})):
            with self.subTest(instructions=instructions):
                self.instructions, self.weights = instructions, weights
                self.save_profile()
                region = self.select()
                self.assertFalse(region.available)
                self.assertIn("No sampled verified CFG cycle", region.unavailable_reason)

    def test_indirect_and_unknown_transfers_do_not_gain_fallthrough_edges(self):
        for transfer in ("br x8", "braa x8, x9", "eret", "svc #0"):
            with self.subTest(transfer=transfer):
                self.instructions = ["add x0, x0, #1", transfer, f"b 0x{START:x}"]
                self.save_profile()
                region = self.select()
                self.assertFalse(region.available)
                self.assertIn("No sampled verified CFG cycle", region.unavailable_reason)

    def test_function_boundaries_and_missing_instructions_are_not_bridged(self):
        self.instructions = ["add x0, x0, #1", f"b 0x{START + 64:x}"]
        self.next_instructions = [f"b 0x{START:x}"]
        self.save_profile()
        self.assertFalse(self.select().available)
        self.instructions = ["add x0, x0, #1", "add x1, x1, #1", f"b 0x{START:x}"]
        self.next_instructions = ["ret"]
        self.omitted = {1}
        self.save_profile()
        self.assertFalse(self.select().available)

    def test_duplicate_disassembly_addresses_fail_closed(self):
        self.save_profile()
        self.duplicate_disassembly = True
        region = self.select()
        self.assertFalse(region.available)
        self.assertIn("Duplicate instruction", region.unavailable_reason)

    def test_search_limits_never_return_a_truncated_noncycle(self):
        self.instructions = ["add x0, x0, #1", "add x1, x1, #1", f"b.ne 0x{START:x}"]
        self.save_profile()
        with patch.dict(sampled_mca._LIMITS, {"max_cycle_instructions": 2}):
            region = self.select()
        self.assertFalse(region.available)
        self.assertIn("No sampled verified CFG cycle", region.unavailable_reason)
        self.assertIn("did stop at its limits (2 instructions", region.unavailable_reason)
        self.assertTrue(region.provenance["searches"][0]["search_truncated"])

    def test_x86_boundaries_and_indirect_jump_are_not_fixed_width_guesses(self):
        self.architecture = "x86_64"
        self.binary.write_bytes(macho_bytes("x86_64"))
        self.debug.write_bytes(macho_bytes("x86_64", debug=True))
        self.instructions = ["addq $1, %rax", f"jne 0x{START:x}", "retq"]
        self.save_profile()
        region = sampled_mca.select_sampled_region(self.profile, "inner", self.source, "x86_64")
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.loop_insns, ["\taddq $1, %rax"])
        self.instructions = ["addq $1, %rax", "jmpq *%rax", f"jmp 0x{START:x}"]
        self.save_profile()
        region = sampled_mca.select_sampled_region(self.profile, "inner", self.source, "x86_64")
        self.assertFalse(region.available)

    def test_prefixed_direct_branches_keep_their_cycle_edges(self):
        self.architecture = "x86_64"
        self.binary.write_bytes(macho_bytes("x86_64"))
        self.debug.write_bytes(macho_bytes("x86_64", debug=True))
        for prefix in ("bnd", "data16", "bnd notrack"):
            with self.subTest(prefix=prefix):
                self.instructions = ["addq %rcx, %rax", f"{prefix} jmp 0x{START:x}"]
                self.save_profile()
                region = sampled_mca.select_sampled_region(self.profile, "inner", self.source, "x86_64")
                self.assertTrue(region.available, region.unavailable_reason)
                self.assertEqual(region.provenance["selected_addresses"], [hex(START), hex(START + 4)])
                self.assertEqual(region.selection_method, "sampled_cfg_cycle")

    def test_hot_counter_branch_is_not_dropped_or_replaced_by_cold_cycle(self):
        self.architecture = "x86_64"
        self.binary.write_bytes(macho_bytes("x86_64"))
        self.debug.write_bytes(macho_bytes("x86_64", debug=True))
        for op in ("loop", "loope", "loopne", "loopz", "loopnz", "addr32 loop"):
            with self.subTest(op=op):
                self.instructions = ["addq %rcx, %rax", f"jne 0x{START:x}",
                                     "addq %rcx, %rax", f"{op} 0x{START + 8:x}", "retq"]
                self.weights = {0: 5, 2: 70}
                self.save_profile()
                region = sampled_mca.select_sampled_region(self.profile, "inner", self.source, "x86_64")
                self.assertTrue(region.available, region.unavailable_reason)
                self.assertEqual(region.selection_method, "sampled_cfg_cycle_with_counter_branches")
                self.assertFalse(region.provenance["rankable"])
                self.assertEqual(region.provenance["selected_sample_weight"], 70)
                self.assertEqual(region.provenance["counter_branch_addresses"], [hex(START + 12)])
                self.assertIn(f"\t{op} 0x{START + 8:x}", region.loop_insns)


    def test_context_tampering_and_duplicate_context_addresses_fail_closed(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                document = self.save_profile()
                context = document["sampled_code"]["sites"][0]["context"]
                if duplicate:
                    context.append(dict(context[0]))
                else:
                    context[0]["instruction"] = "mul x0, x0, x1"
                self.replace_profile(document)
                region = self.select()
                self.assertFalse(region.available)
                self.assertIn("context", region.unavailable_reason.lower())

    def test_exact_sampled_file_line_resolves_inline_function_without_compilation(self):
        self.save_profile()
        region = sampled_mca.select_sampled_region(self.profile, "codec.c:42", self.directory, "aarch64")
        self.assertTrue(region.available, region.unavailable_reason)
        self.assertEqual(region.provenance["resolved_function"], "inner")
        self.assertEqual(region.provenance["resolved_source"], str(self.source))
        self.assertEqual(region.provenance["selected_sample_weight"], 30)
        self.assertEqual(region.provenance["artifact_sha256"], hashlib.sha256(self.binary.read_bytes()).hexdigest())
        self.assertEqual(region.provenance["image_uuid"], IMAGE_UUID)

    def test_absolute_and_explicit_relative_sampled_line_selectors_are_path_exact(self):
        self.save_profile()
        for selector in (f"{self.source}:42", "./codec.c:42", "../" + self.directory.name + "/codec.c:42"):
            with self.subTest(selector=selector), patch("os.getcwd", return_value=str(self.directory)):
                region = sampled_mca.select_sampled_region(self.profile, selector, self.source, "aarch64")
                self.assertTrue(region.available, region.unavailable_reason)
        with patch("os.getcwd", return_value=str(self.directory.parent)):
            wrong = sampled_mca.select_sampled_region(self.profile, "./codec.c:42", self.source, "aarch64")
        self.assertFalse(wrong.available)
        self.assertIn("no exact sampled", wrong.unavailable_reason)

    def test_unsampled_or_ambiguous_file_line_does_not_guess_function(self):
        self.save_profile()
        region = sampled_mca.select_sampled_region(self.profile, "codec.c:43", self.source, "aarch64")
        self.assertFalse(region.available)
        self.assertIn("unsampled lines", region.unavailable_reason)
        self.frames[1]["Line"] = 42
        self.save_profile()
        region = sampled_mca.select_sampled_region(self.profile, "codec.c:42", self.source, "aarch64")
        self.assertFalse(region.available)
        self.assertIn("Ambiguous", region.unavailable_reason)


if __name__ == "__main__":
    unittest.main()

