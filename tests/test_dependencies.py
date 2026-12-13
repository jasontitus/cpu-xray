"""Real decoder bytes exercise release register and path-proof edge cases."""
import builtins
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

from cpu_xray import dependencies as dep
from cpu_xray import ir_asm_analyzer as analyzer
from cpu_xray import sampled_code as sampled
from cpu_xray import sampled_mca as selection


HAS_CAPSTONE = importlib.util.find_spec("capstone") is not None


class PrerequisiteTests(unittest.TestCase):
    def test_missing_decoder_is_explicit_and_does_not_load_profile(self):
        original = builtins.__import__

        def without_capstone(name, *args, **kwargs):
            if name == "capstone":
                raise ImportError("not installed")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_capstone), patch.object(dep.release_compare, "_load") as load:
            result = dep.analyze_dependencies("profile.json", "target", "source.c", "x86_64")
        self.assertFalse(result["available"])
        self.assertIn("metal-xray[dependencies]", result["unavailable_reason"])
        load.assert_not_called()


@unittest.skipUnless(HAS_CAPSTONE, "optional Capstone decoder is not installed")
class DependencyTests(unittest.TestCase):
    def cycle(self, instructions, isa="x86_64", conditional=False):
        address = 0x1000
        encodings = []
        for raw in instructions:
            data = bytes.fromhex(raw)
            encodings.append((address, data))
            address += len(data)
        if isa == "x86_64":
            opcode = b"\x75" if conditional else b"\xeb"
            branch = opcode + struct.pack("b", 0x1000 - address - 2)
        elif conditional:
            branch = struct.pack("<I", 0x54000001 | (((0x1000 - address) // 4 & 0x7FFFF) << 5))
        else:
            branch = struct.pack("<I", 0x14000000 | ((0x1000 - address) // 4 & 0x3FFFFFF))
        encodings.append((address, branch))
        records, _ = dep._decode_cycle(encodings, isa)
        edges, unresolved = dep._dependencies(records)
        return records, edges, unresolved, encodings

    def edge(self, edges, producer, consumer, register, low=0, high=64, distance=0):
        self.assertIn({"kind": "RAW", "producer_address": hex(producer), "consumer_address": hex(consumer),
                       "register": register, "bit_start": low, "bit_end": high, "iteration_distance": distance}, edges)

    def test_x86_high_byte_partial_write_retains_other_producers(self):
        records, edges, _, _ = self.cycle(["4889d0", "b401", "4889c3"])
        self.edge(edges, 0x1000, 0x1005, "rax", 0, 8)
        self.edge(edges, 0x1003, 0x1005, "rax", 8, 16)
        self.edge(edges, 0x1000, 0x1005, "rax", 16, 64)
        self.assertEqual(records[1]["explicit_writes"], ["ah"])

    def test_x86_32bit_write_zero_extends_and_kills_previous_full_write(self):
        _, edges, _, _ = self.cycle(["4889d0", "b801000000", "4889c3"])
        self.edge(edges, 0x1003, 0x1008, "rax")
        self.assertFalse(any(e["producer_address"] == "0x1000" and e["consumer_address"] == "0x1008" for e in edges))

    def test_x86_flags_preserve_carry_through_increment(self):
        records, edges, _, _ = self.cycle(["4801d0", "48ffc3", "4811c8"], conditional=True)
        self.edge(edges, 0x1000, 0x1006, "flags.cf", high=1)
        self.edge(edges, 0x1006, 0x1009, "flags.zf", high=1)
        self.assertIn("rflags", records[2]["implicit_reads"])
        self.assertFalse(any(e["producer_address"] == "0x1003" and e["register"] == "flags.cf" for e in edges))

    def test_read_modify_write_has_loop_carried_raw(self):
        _, edges, _, _ = self.cycle(["4801d0"])
        self.edge(edges, 0x1000, 0x1000, "rax", distance=1)

    def test_implicit_multiply_registers_and_undefined_flags(self):
        records, edges, unresolved, _ = self.cycle(["f7e1"], conditional=True)
        self.assertIn("eax", records[0]["implicit_reads"])
        self.assertIn("edx", records[0]["implicit_writes"])
        self.edge(edges, 0x1000, 0x1000, "rax", high=32, distance=1)
        self.assertTrue(any(item["reason"] == "undefined producer flags" and item["register"] == "flags.zf" for item in unresolved))
        self.assertFalse(any(item["register"] == "flags.zf" for item in edges))

    def test_legacy_simd_partial_and_vex_upper_zeroing(self):
        records, edges, _, _ = self.cycle(["660f6fc1", "c5fdefc1"])
        self.edge(edges, 0x1000, 0x1004, "zmm0", high=128)
        self.edge(edges, 0x1004, 0x1004, "zmm0", low=128, high=256, distance=1)
        self.assertEqual(records[0]["writes"][0]["bit_end"], 128)
        self.assertEqual(records[1]["writes"][0]["bit_end"], 512)

    def test_aarch64_writes_zero_extend_w_alias(self):
        _, edges, _, _ = self.cycle(["20008052", "0100028b"], "aarch64")
        self.edge(edges, 0x1000, 0x1004, "x0")

    def test_aarch64_scalar_simd_write_clears_upper_alias(self):
        records, edges, _, _ = self.cycle(["2000c03d", "0028211e", "2000803d"], "aarch64")
        self.edge(edges, 0x1000, 0x1004, "v0", high=32)
        self.edge(edges, 0x1004, 0x1008, "v0", high=128)
        self.assertEqual(records[1]["writes"][0]["bit_end"], 128)
        self.assertTrue(records[0]["memory_access"])

    def test_fmov_simd_to_w_reads_32_bits_and_zero_extends_x_alias(self):
        records, edges, _, _ = self.cycle(["3a00c03d", "4a03261e", "4b01028b"], "aarch64")
        self.edge(edges, 0x1000, 0x1004, "v26", high=32)
        self.edge(edges, 0x1004, 0x1008, "x10")
        self.assertEqual(records[1]["explicit_reads"], ["s26"])
        self.assertEqual(records[1]["writes"], [dep._span("x10", 0, 64)])

    def test_fmov_general_to_simd_clears_upper_bits(self):
        for move, source, width in (("5a01271e", "w10", 32), ("fa02679e", "x23", 64)):
            with self.subTest(move=move):
                records, edges, _, _ = self.cycle([move, "3a00803d"], "aarch64")
                self.edge(edges, 0x1000, 0x1004, "v26", high=128)
                self.assertEqual(records[0]["explicit_reads"], [source])
                self.assertEqual(records[0]["reads"][0]["bit_end"], width)
                self.assertEqual(records[0]["writes"], [dep._span("v26", 0, 128)])

    def test_fmov_double_to_x_reads_only_low_64_bits(self):
        records, edges, _, _ = self.cycle(["fa02679e", "4b03669e"], "aarch64")
        self.edge(edges, 0x1000, 0x1004, "v26")
        self.assertEqual(records[1]["writes"], [dep._span("x11", 0, 64)])

    def test_fmov_scalar_register_alias_widths(self):
        for move, width in (("2040201e", 32), ("2040601e", 64)):
            with self.subTest(width=width):
                records, edges, _, _ = self.cycle([move, "2000803d"], "aarch64")
                self.assertEqual(records[0]["reads"], [dep._span("v1", 0, width)])
                self.edge(edges, 0x1000, 0x1004, "v0", high=128)

    def test_half_fmov_missing_decoder_metadata_fails_closed(self):
        # Capstone 5 supplies neither operand access nor regs_access for these
        # FP16 forms. Do not infer roles from operand order or mnemonic text.
        for move in ("2040e01e", "4a03e61e", "5a01e71e"):
            with self.subTest(move=move), self.assertRaisesRegex(ValueError, "register access is missing"):
                self.cycle([move], "aarch64")

    def test_fmov_upper_lane_transfers_remain_unsupported(self):
        for move in ("fa02af9e", "4b03ae9e"):
            with self.subTest(move=move), self.assertRaisesRegex(ValueError, "lane access"):
                self.cycle([move], "aarch64")

    def test_ushr_does_not_create_false_old_destination_chain(self):
        records, edges, _, _ = self.cycle(["3b00c03d", "3a00c03d", "5b070c6f"], "aarch64")
        self.edge(edges, 0x1004, 0x1008, "v26", high=128)
        self.assertFalse(any(edge["consumer_address"] == "0x1008" and edge["register"] == "v27" for edge in edges))
        self.assertEqual(records[2]["explicit_reads"], ["v26"])
        self.assertEqual(records[2]["explicit_writes"], ["v27"])

    def test_ushr_in_place_and_narrow_alias_dependencies(self):
        records, edges, _, _ = self.cycle(["5a070c2f"], "aarch64")
        self.edge(edges, 0x1000, 0x1000, "v26", high=64, distance=1)
        self.assertEqual(records[0]["writes"], [dep._span("v26", 0, 128)])

    def test_movi_kills_old_vector_and_shrn_reads_full_source(self):
        records, edges, _, _ = self.cycle(["80e7024f", "01840c0f", "2100261e"], "aarch64")
        self.assertEqual(records[0]["reads"], [])
        self.assertEqual(records[0]["writes"], [dep._span("v0", 0, 128)])
        self.edge(edges, 0x1000, 0x1004, "v0", high=128)
        self.edge(edges, 0x1004, 0x1008, "v1", high=32)
        self.assertEqual(records[1]["writes"], [dep._span("v1", 0, 128)])
        _, inplace, _, _ = self.cycle(["21840c0f"], "aarch64")
        self.edge(inplace, 0x1000, 0x1000, "v1", high=128, distance=1)

    def test_tbl_does_not_read_old_destination_but_tbx_does(self):
        records, edges, _, _ = self.cycle(["2000024e"], "aarch64")
        self.assertEqual(records[0]["explicit_reads"], ["v1", "v2"])
        self.assertFalse(any(edge["register"] == "v0" for edge in edges))
        _, edges, _, _ = self.cycle(["2010024e"], "aarch64")
        self.edge(edges, 0x1000, 0x1000, "v0", high=128, distance=1)

    def test_tbl_aliased_table_and_index_keep_true_dependencies(self):
        for encoding in ("0000024e", "2000004e", "0020024e", "0040034e", "0060044e"):
            with self.subTest(encoding=encoding):
                _, edges, _, _ = self.cycle([encoding], "aarch64")
                self.edge(edges, 0x1000, 0x1000, "v0", high=128, distance=1)

    def test_table_lookup_reads_all_table_registers_and_narrow_index(self):
        for encoding in ("0060040e", "0070040e"):
            with self.subTest(encoding=encoding):
                records, _, _, _ = self.cycle([encoding], "aarch64")
                spans = {item["register"]: item["bit_end"] for item in records[0]["reads"]}
                self.assertEqual(spans, {"v0": 128, "v1": 128, "v2": 128, "v3": 128, "v4": 64})
                self.assertTrue(records[0]["access_adjustments"])

    def test_addp_tracks_both_source_vectors(self):
        _, edges, _, _ = self.cycle(["3a00c03d", "3b00c03d", "5abf3b4e"], "aarch64")
        self.edge(edges, 0x1000, 0x1008, "v26", high=128)
        self.edge(edges, 0x1004, 0x1008, "v27", high=128)

    def test_saturating_simd_reports_unproven_status_chain(self):
        records, edges, _, encodings = self.cycle(["7b2f336e"], "aarch64")
        self.edge(edges, 0x1000, 0x1000, "v27", high=128, distance=1)
        self.assertIn("FPSR.QC", records[0]["unproven_effects"][0])
        with tempfile.TemporaryDirectory() as directory:
            artifact = self.artifact(directory, encodings, records, isa="aarch64")
            with patch.object(dep.release_compare, "_load", return_value=artifact):
                result = dep.analyze_dependencies("profile.json", "hot", "source.c", "aarch64")
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["chain_confidence"], "partial")
        self.assertFalse(result["complete_architectural_chain"])
        self.assertEqual(result["unproven_effects"][0]["address"], "0x1000")

    def test_aarch64_flags_and_read_modify_write(self):
        records, edges, _, _ = self.cycle(["000400b1", "200080f2"], "aarch64", conditional=True)
        self.edge(edges, 0x1000, 0x1008, "nzcv", high=4)
        self.edge(edges, 0x1000, 0x1004, "x0")
        self.edge(edges, 0x1004, 0x1000, "x0", distance=1)
        self.assertIn("x0", records[1]["explicit_reads"])

    def test_aarch64_conditional_compare_possible_inputs_and_defined_flags(self):
        # CCMP/CCMN, W/X, register/immediate forms. All outcomes write NZCV;
        # the selected comparison/fallback result is deliberately not inferred.
        for raw in ("c0204f7a", "c0204ffa", "c0204f3a", "c0204fba",
                    "c0284f7a", "c0284ffa", "c0284f3a", "c0284fba"):
            with self.subTest(raw=raw):
                records, edges, _, encodings = self.cycle(
                    ["c6000091", "ef010091", "000400b1", raw],
                    "aarch64", conditional=True)
                width = 64 if raw.endswith(("fa", "ba")) else 32
                self.edge(edges, 0x1000, 0x100c, "x6", high=width)
                if raw[2:4] == "20":
                    self.edge(edges, 0x1004, 0x100c, "x15", high=width)
                else:
                    self.assertFalse(any(e["consumer_address"] == "0x100c"
                                         and e["register"] == "x15" for e in edges))
                self.edge(edges, 0x1008, 0x100c, "nzcv", high=4)
                self.edge(edges, 0x100c, 0x1010, "nzcv", high=4)
                self.assertFalse(any(e["producer_address"] == "0x1008"
                                     and e["consumer_address"] == "0x1010" for e in edges))
                self.assertEqual(records[3]["writes"], [dep._span("nzcv", 0, 4)])
                with tempfile.TemporaryDirectory() as directory:
                    artifact = self.artifact(directory, encodings, records, isa="aarch64")
                    with patch.object(dep.release_compare, "_load", return_value=artifact):
                        result = dep.analyze_dependencies("profile.json", "hot", "source.c", "aarch64")
                self.assertTrue(result["available"], result["unavailable_reason"])
                self.edge(result["dependencies"], 0x1008, 0x100c, "nzcv", high=4)
                self.edge(result["dependencies"], 0x100c, 0x1010, "nzcv", high=4)

    def test_aarch64_conditional_compare_keeps_possible_loop_carried_flags(self):
        for condition in range(16):
            with self.subTest(condition=condition):
                raw = struct.pack("<I", 0x7a4f00cf | condition << 12).hex()
                records, edges, _, _ = self.cycle([raw], "aarch64", conditional=True)
                self.edge(edges, 0x1000, 0x1000, "nzcv", high=4, distance=1)
                self.edge(edges, 0x1000, 0x1004, "nzcv", high=4)
                self.assertIn("w6", records[0]["explicit_reads"])
                self.assertIn("w15", records[0]["explicit_reads"])

    def test_aarch64_conditional_compare_requires_decoder_flag_effects(self):
        cs, constants, decoder, _ = dep._decoder("aarch64")
        instruction = next(decoder.disasm(bytes.fromhex("c0204f7a"), 0x1000))
        reads, writes = instruction.regs_access()
        for missing in ("read", "write", "update", "source"):
            with self.subTest(missing=missing):
                proxy = SimpleNamespace(
                    id=instruction.id, operands=instruction.operands,
                    reg_name=instruction.reg_name, update_flags=missing != "update",
                    regs_access=lambda: (
                        [r for r in reads if not (missing == "read" and r == constants.ARM64_REG_NZCV)
                         and not (missing == "source" and r == constants.ARM64_REG_W6)],
                        [] if missing == "write" else writes))
                with self.assertRaisesRegex(ValueError, "Decoder omitted conditional compare"):
                    dep._accesses(proxy, "aarch64", cs, constants, dep._aliases("aarch64"))

    def test_aarch64_unreviewed_flag_instruction_stays_unavailable(self):
        # FCMP has FP exception/control semantics not covered by integer CCMP.
        with self.assertRaisesRegex(ValueError, "Unsupported instruction semantics"):
            self.cycle(["2020611e"], "aarch64")

    def test_aarch64_postindex_keeps_address_writeback_dependency(self):
        records, edges, _, _ = self.cycle(["2004c13c"], "aarch64")
        self.edge(edges, 0x1000, 0x1000, "x1", distance=1)
        self.assertIn("x1", records[0]["decoder_writes"])

    def test_memory_does_not_invent_store_load_raw(self):
        records, edges, _, _ = self.cycle(["488903", "488b0b"])
        self.assertTrue(all(item["memory_access"] for item in records[:2]))
        self.assertFalse(any(e["producer_address"] == "0x1000" and e["consumer_address"] == "0x1003" for e in edges))

    def test_lea_is_not_memory_access(self):
        records, _, _, _ = self.cycle(["488d03"])
        self.assertFalse(records[0]["memory_access"])
        self.assertIn("rbx", records[0]["decoder_reads"])

    def test_unsupported_semantics_never_bridge_a_chain(self):
        for raw in ("48d1d0", "480fc1c3", "e800000000", "ffe0", "0f05", "e2fe", "64 48 8b 00", "62f17d48efc1"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.cycle(["4801d0", raw, "4889c3"])

    def test_decoder_boundary_disagreement_rejects(self):
        with self.assertRaisesRegex(ValueError, "boundary mismatch"):
            dep._decode_cycle([(0x1000, b"\x90\x90")], "x86_64")

    def test_non_address_order_cycle_is_preserved(self):
        # 0x1000 -> 0x1020 -> 0x1010 -> 0x1000, not sorted PCs.
        encodings = [(0x1000, bytes.fromhex("eb1e")), (0x1020, bytes.fromhex("ebeE")), (0x1010, bytes.fromhex("ebee"))]
        records, _ = dep._decode_cycle(encodings, "x86_64")
        self.assertEqual([item["address"] for item in records], ["0x1000", "0x1020", "0x1010"])
        with self.assertRaisesRegex(ValueError, "control flow disagrees"):
            dep._decode_cycle(sorted(encodings), "x86_64")

    def test_unproven_fallthrough_rejects(self):
        with self.assertRaisesRegex(ValueError, "unproven fallthrough"):
            dep._decode_cycle([(0x1000, b"\x90"), (0x1010, bytes.fromhex("ebee"))], "x86_64")

    def artifact(self, directory, encodings, records, *, slice_offset=0, isa="x86_64"):
        binary = Path(directory) / "release"
        code = b"".join(raw for _, raw in encodings)
        segment = struct.pack("<II16sQQQQiiII", 0x19, 72, b"__TEXT", 0xF00, 0x100 + len(code),
                              0, 0x100 + len(code), 5, 5, 0, 0)
        cpu, subtype = (0x0100000C, 0) if isa == "aarch64" else (0x01000007, 3)
        header = struct.pack("<8I", 0xFEEDFACF, cpu, subtype, 2, 1, len(segment), 0, 0)
        contents = (header + segment).ljust(0x100, b"\0") + code
        binary.write_bytes(b"\0" * slice_offset + contents)
        # llvm-objdump branch targets omit Capstone's immediate '#' prefix.
        instructions = [selection._Instruction(int(item["address"], 16), item["size"],
                                                item["instruction"].replace("#0x", "0x")) for item in records]
        provenance = {"artifact": str(binary), "function_start": "0x1000", "function_end": hex(0x1000 + len(code)),
                      "cycle_block_addresses": ["0x1000"], "cycle_edges": [["0x1000", "0x1000"]],
                      "selected_addresses": [item["address"] for item in records]}
        return SimpleNamespace(region=SimpleNamespace(provenance=provenance),
                               metadata=SimpleNamespace(slice_offset=slice_offset, slice_size=len(contents),
                                                        executable_ranges=[(0x1000, 0x1000 + len(code))]),
                               body=lambda start, end: instructions, recheck=Mock())

    def test_api_reads_actual_release_bytes_and_returns_json_safe_edges(self):
        records, _, _, encodings = self.cycle(["4801d0"], conditional=True)
        with tempfile.TemporaryDirectory() as directory:
            artifact = self.artifact(directory, encodings, records, slice_offset=0x200)
            with patch.object(dep.release_compare, "_load", return_value=artifact) as load:
                result = dep.analyze_dependencies("profile.json", "hot", "source.c", "x86_64")
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertFalse(result["memory_dependencies"]["available"])
        self.edge(result["loop_carried_dependencies"], 0x1000, 0x1000, "rax", distance=1)
        load.assert_called_once_with("profile.json", "hot", "source.c", "x86_64")
        artifact.recheck.assert_called_once()
        json.dumps(result, allow_nan=False)

    def test_full_verified_release_loader_uses_decoder_bytes(self):
        records, _, _, encodings = self.cycle(["4801d0"], conditional=True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            binary, debug, source, profile = [root / name for name in ("release", "release.dwarf", "hot.c", "profile.json")]
            image_uuid = uuid.UUID("17a0c685-2a77-4eca-bebd-c17de2a956d5")
            identity = struct.pack("<II", 0x1B, 24) + image_uuid.bytes
            code = b"".join(raw for _, raw in encodings)
            section = struct.pack("<16s16sQQIIIIIIII", b"__text", b"__TEXT", 0x1000, len(code),
                                  0x100, 0, 0, 0, 0x80000400, 0, 0, 0)
            segment = struct.pack("<II16sQQQQiiII", 0x19, 72 + len(section), b"__TEXT",
                                  0xF00, 0x100 + len(code) + 3, 0, 0x100 + len(code) + 3, 5, 5, 1, 0) + section
            commands = segment + identity + struct.pack("<IIII", 0x26, 16, 0x100 + len(code), 3)
            binary.write_bytes((struct.pack("<8I", 0xFEEDFACF, 0x01000007, 3, 2, 3, len(commands), 0, 0)
                                + commands).ljust(0x100, b"\0") + code + b"\x80\x02\0")
            debug.write_bytes(struct.pack("<8I", 0xFEEDFACF, 0x01000007, 3, 10, 1, len(identity), 0, 0) + identity)
            source.write_text("int hot(int x) { return x + 1; }\n")

            def run_tool(command, **kwargs):
                if command[0].endswith("llvm-objdump"):
                    raw = "--no-show-raw-insn" not in command
                    lines = ["Disassembly of section __TEXT,__text:", "1000 <hot>:"]
                    for item in records:
                        encoding = " ".join(item["bytes"][i:i + 2] for i in range(0, len(item["bytes"]), 2))
                        lines.append(f'{item["address"][2:]}: {encoding + " " if raw else ""}{item["instruction"]}')
                    return subprocess.CompletedProcess(command, 0, "\n".join(lines), "")
                frames = [{"Address": address, "Symbol": [{"FunctionName": "hot", "FileName": str(source), "Line": 1, "Column": 1}]}
                          for address in kwargs["input"].splitlines()]
                return subprocess.CompletedProcess(command, 0, "\n".join(json.dumps(frame) for frame in frames), "")

            finder = lambda name: "/mock/" + name
            with patch.object(analyzer, "_find_llvm_tool", side_effect=finder), \
                    patch.object(dep.release_compare, "_find_llvm_tool", side_effect=finder), \
                    patch.object(sampled.subprocess, "run", side_effect=run_tool):
                report = sampled.resolve_sampled_code(binary, {0x2000: 10.0}, runtime_load_address=0x1F00,
                                                      image_uuid=str(image_uuid).upper(), architecture="x86_64",
                                                      total_sample_weight=10.0, debug_file=debug)
                self.assertTrue(report.available, report.unavailable_reason)
                profile.write_text(json.dumps({"mode": "xctrace:instructions", "total_weight": 10.0, "sampled_code": report.to_dict()}))
                result = dep.analyze_dependencies(profile, "hot", source, "x86_64")
        self.assertTrue(result["available"], result["unavailable_reason"])
        self.assertEqual(result["instructions"][0]["bytes"], "4801d0")
        self.edge(result["loop_carried_dependencies"], 0x1000, 0x1000, "rax", distance=1)

    def test_profile_identity_failure_stays_unavailable(self):
        with patch.object(dep.release_compare, "_load", side_effect=ValueError("Artifact SHA-256 mismatch")):
            result = dep.analyze_dependencies("profile.json", "hot", "source.c", "x86_64")
        self.assertFalse(result["available"])
        self.assertEqual(result["dependencies"], [])
        self.assertIn("SHA-256", result["unavailable_reason"])

    def test_cycle_order_proof_rejects_reordered_selected_addresses(self):
        records, _, _, encodings = self.cycle(["4801d0"], conditional=True)
        with tempfile.TemporaryDirectory() as directory:
            artifact = self.artifact(directory, encodings, records)
            artifact.region.provenance["selected_addresses"].reverse()
            with patch.object(dep.release_compare, "_load", return_value=artifact):
                result = dep.analyze_dependencies("profile.json", "hot", "source.c", "x86_64")
        self.assertFalse(result["available"])
        self.assertIn("instruction order", result["unavailable_reason"])
        self.assertEqual(result["dependencies"], [])

    def test_artifact_change_discards_all_dependencies(self):
        records, _, _, encodings = self.cycle(["4801d0"], conditional=True)
        with tempfile.TemporaryDirectory() as directory:
            artifact = self.artifact(directory, encodings, records)
            artifact.recheck.side_effect = ValueError("Retained release artifact changed")
            with patch.object(dep.release_compare, "_load", return_value=artifact):
                result = dep.analyze_dependencies("profile.json", "hot", "source.c", "x86_64")
        self.assertFalse(result["available"])
        self.assertEqual(result["dependencies"], [])

    def test_undefined_flags_api_marks_chain_partial(self):
        records, _, _, encodings = self.cycle(["f7e1"], conditional=True)
        with tempfile.TemporaryDirectory() as directory:
            artifact = self.artifact(directory, encodings, records)
            with patch.object(dep.release_compare, "_load", return_value=artifact):
                result = dep.analyze_dependencies("profile.json", "hot", "source.c", "x86_64")
        self.assertFalse(result["available"])
        self.assertEqual(result["chain_confidence"], "partial")
        self.assertIn("undefined producer", result["unavailable_reason"])


if __name__ == "__main__":
    unittest.main()
