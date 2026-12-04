"""Deterministic sampled-PC identity, ASLR, instruction, and DWARF regressions."""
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


IMAGE_UUID = "AD0C3029-8C77-3D77-A4BD-9430E4BE44FD"
TEXT = 0x100000000
LOAD = 0x10404C000
START = TEXT + 0x1000
RUNTIME = LOAD + 0x1000


def macho_bytes(architecture="arm64", image_uuid=IMAGE_UUID, *, stubs=False, function_starts=True):
    cpu, subtype = {"arm64": (0x0100000C, 0), "arm64e": (0x0100000C, 2),
                    "x86_64": (0x01000007, 3), "x86_64h": (0x01000007, 8)}[architecture]
    section = struct.pack("<16s16sQQIIIIIIII", b"__text", b"__TEXT", START, 0x100,
                          0x1000, 2, 0, 0, 0x80000400, 0, 0, 0)
    if stubs:
        section += struct.pack("<16s16sQQIIIIIIII", b"__stubs", b"__TEXT", START + 0x100, 12,
                               0x1100, 2, 0, 0, 0x80000408, 0, 0, 12)
    segment = struct.pack("<II16sQQQQiiII", 0x19, 72 + len(section), b"__TEXT",
                          TEXT, 0x2000, 0, 0x2000, 5, 5, 2 if stubs else 1, 0) + section
    identity = struct.pack("<II", 0x1B, 24) + uuid.UUID(image_uuid).bytes
    commands = segment + identity
    if function_starts:
        commands += struct.pack("<IIII", 0x26, 16, 0x1F00, 4)
    header = struct.pack("<8I", 0xFEEDFACF, cpu, subtype, 2, 3 if function_starts else 2, len(commands), 0, 0)
    contents = (header + commands).ljust(0x1000, b"\0") + b"\x1f\x20\x03\xd5" * (67 if stubs else 64)
    return contents.ljust(0x1F00, b"\0") + b"\x80\x20\x40\0" if function_starts else contents


def dsym_bytes(architecture="arm64", image_uuid=IMAGE_UUID):
    cpu, subtype = {"arm64": (0x0100000C, 0), "arm64e": (0x0100000C, 2),
                    "x86_64": (0x01000007, 3), "x86_64h": (0x01000007, 8)}[architecture]
    identity = struct.pack("<II", 0x1B, 24) + uuid.UUID(image_uuid).bytes
    # An identity-only MH_DSYM deliberately supplies no executable instructions.
    return struct.pack("<8I", 0xFEEDFACF, cpu, subtype, 10, 1, len(identity), 0, 0) + identity


def disassembly():
    return ("Disassembly of section __TEXT,__text:\n"
            f"{START:016x} <release_outer>:\n" +
            "".join(f"{START + 4 * i:x}:\tadd\tx0, x0, #0x{i:x}\n" for i in range(16)) +
            f"{START + 64:016x} <next_function>:\n"
            f"{START + 64:x}:\tret\n"
            f"{START + 68:x}:\t<unknown>\n"
            f"{START + 72:x}:\t.long\t0x12345678\n")


def frame(function="inner", filename="codec.rs", line=42, column=3):
    return {"FunctionName": function, "FileName": filename, "Line": line, "Column": column}


class SampledCodeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.binary = Path(directory.name).resolve() / "renamed release binary"
        self.binary.write_bytes(macho_bytes())
        self.asm = disassembly()
        self.inline = [frame(), frame("release_outer", "bench.rs", 18, 1)]
        self.symbolizer_output = None
        self.atos_output = None
        self.atos_chain = ["raw_inner (in release) (/project/codec.rs:42)",
                           "raw_outer (in release) (/project/bench.rs:18)"]
        self.atos_status = 0
        self.tool_error = None
        self.tools = {"llvm-objdump", "llvm-symbolizer"}
        self.calls = []
        finder = patch.object(analyzer, "_find_llvm_tool", side_effect=lambda name: f"/mock/{name}" if name in self.tools else None)
        runner = patch.object(sampled.subprocess, "run", side_effect=self.run_tool)
        finder.start()
        runner.start()
        self.addCleanup(finder.stop)
        self.addCleanup(runner.stop)
        demangler = patch("cpu_xray.hotspot.demangle_symbols",
                          side_effect=lambda names: {name: name.replace("raw_", "decoded::") for name in names})
        demangler.start()
        self.addCleanup(demangler.stop)

    def run_tool(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if self.tool_error:
            raise self.tool_error
        if command[0].endswith("llvm-objdump"):
            with Path(command[-1]).open("rb") as artifact:
                magic = artifact.read(4)
            if magic == b"\xca\xfe\xba\xbe":
                # Universal dispatch uses named headings and omits __stubs.
                return subprocess.CompletedProcess(command, 0,
                                                   f"release_outer:\n{START:x}:\tret\n", "")
            return subprocess.CompletedProcess(command, 0, self.asm, "")
        if command[0].endswith("/atos"):
            addresses = command[command.index("-l") + 2:]
            text = self.atos_output
            if text is None:
                text = "".join("\n".join(self.atos_chain) + "\n\x1f\n" for _ in addresses)
            return subprocess.CompletedProcess(command, self.atos_status, text,
                                               "atos could not read debug map" if self.atos_status else "")
        text = self.symbolizer_output
        if text is None:
            # Responses intentionally reordered: joining by positional zip is unsafe.
            text = "\n".join(json.dumps({"Address": address, "Symbol": self.inline})
                             for address in reversed(kwargs["input"].splitlines()))
        return subprocess.CompletedProcess(command, 0, text, "")

    def resolve(self, weights=None, **kwargs):
        settings = dict(runtime_load_address=LOAD, image_uuid=IMAGE_UUID,
                        architecture="arm64", total_sample_weight=100.0)
        settings.update(kwargs)
        return sampled.resolve_sampled_code(self.binary, {RUNTIME: 30.0} if weights is None else weights, **settings)

    def test_arm_hex_shaped_mnemonic_is_preserved_in_exact_sites_and_context(self):
        self.asm = (f"{START:x} <clear>:\n{START:x}: dc zva, x0\n"
                    f"{START + 4:x}: nop\n{START + 8:x}: dc cvau, x1\n"
                    f"{START + 64:x} <caller>:\n{START + 64:x}: bl 0x{START:x}\n")
        for architecture in ("arm64", "arm64e"):
            self.binary.write_bytes(macho_bytes(architecture))
            native = sampled.NativeCaller(RUNTIME + 68, IMAGE_UUID, architecture, LOAD)
            for contexts in (None, {RUNTIME: {native: 10}, RUNTIME + 4: {native: 20}}):
                with self.subTest(architecture=architecture, callers=contexts is not None):
                    report = self.resolve({RUNTIME: 10, RUNTIME + 4: 20}, architecture=architecture,
                                          caller_context_weights=contexts)
                    sites = {site.runtime_address: site for site in report.sites}
                    self.assertEqual(sites[hex(RUNTIME)].instruction, "dc zva, x0")
                    self.assertEqual([item.instruction for item in sites[hex(RUNTIME + 4)].context],
                                     ["dc zva, x0", "nop", "dc cvau, x1"])

    def test_outlined_arm_callers_keep_leaf_source_missing_and_partition_heat(self):
        self.asm = (f"{START:x} <OUTLINED_FUNCTION_84>:\n{START:x}: ldrb w15, [x20]\n"
                    f"{START + 64:x} <decode>:\n{START + 64:x}: bl 0x{START:x}\n"
                    f"{START + 68:x}: nop\n{START + 72:x}: bl 0x{START:x}\n")
        self.symbolizer_output = "\n".join(json.dumps({"Address": hex(address), "Symbol": chain})
            for address, chain in (
                (START, [frame("OUTLINED_FUNCTION_84", "", 0, 0)]),
                (START + 64, [frame("decode", "lz4.c", 200, 1), frame("safe", "lz4.c", 300, 2)]),
                (START + 72, [frame("decode", "lz4.c", 250, 1)]),
            ))
        debug = self.binary.parent / "matching.dwarf"
        debug.write_bytes(dsym_bytes())
        contexts = {sampled.NativeCaller(RUNTIME + offset, IMAGE_UUID, "arm64", LOAD): weight
                    for offset, weight in ((68, 20), (76, 10))}
        report = self.resolve(caller_context_weights={RUNTIME: contexts}, debug_file=debug)
        site = report.sites[0]
        self.assertEqual(report.mapped_sample_weight, 30)
        self.assertEqual((report.source_sample_weight, report.inline_sample_weight), (0, 0))
        self.assertEqual(report.contextual_sample_weight, 30)
        self.assertEqual(site.source_status, "unavailable")
        self.assertEqual(site.inline_frames[0].function, "OUTLINED_FUNCTION_84")
        self.assertEqual([c.sample_weight for c in site.caller_contexts], [20, 10])
        self.assertEqual([c.sample_pct for c in site.caller_contexts], [20, 10])
        self.assertEqual([c.callsite_address for c in site.caller_contexts], [hex(START + 64), hex(START + 72)])
        self.assertEqual([c.inline_frames[0].line for c in site.caller_contexts], [200, 250])
        self.assertEqual(site.caller_contexts[0].native_return_address, hex(RUNTIME + 68))
        self.assertEqual(len(report.sites), 1)  # Neither return nor callsite gets extra heat.
        self.assertEqual(sum(command[0].endswith("llvm-objdump") for command, _ in self.calls), 1)
        symbol_commands = [command for command, _ in self.calls if command[0].endswith("llvm-symbolizer")]
        self.assertEqual(len(symbol_commands), 1)
        self.assertIn(f"--obj={debug}", symbol_commands[0])

    def test_arm_return_requires_aligned_real_call_not_nearest_instruction(self):
        self.asm = (f"{START:x} <helper>:\n{START:x}: nop\n"
                    f"{START + 64:x} <caller>:\n{START + 64:x}: bl 0x{START:x}\n"
                    f"{START + 68:x}: add x0, x0, #1\n")
        for offset in (64, 65, 69, 72, 0x200):
            with self.subTest(offset=offset):
                native = sampled.NativeCaller(RUNTIME + offset, IMAGE_UUID, "arm64", LOAD)
                report = self.resolve(caller_context_weights={RUNTIME: {native: 30}})
                context = report.sites[0].caller_contexts[0]
                self.assertIsNone(context.instruction)
                self.assertEqual(context.inline_frames, [])
                self.assertIn("No verified call", context.unavailable_reason)
                self.assertEqual(report.contextual_sample_weight, 0)

    def test_x86_calls_require_decoded_bytes_ending_at_native_return(self):
        self.binary.write_bytes(macho_bytes("x86_64"))
        self.asm = (f"{START:x} <helper>:\n{START:x}: 90 nop\n"
                    f"{START + 64:x} <caller>:\n{START + 64:x}: e8 bb ff ff ff callq 0x{START:x}\n"
                    f"{START + 69:x}: ff d0 callq *%rax\n"
                    f"{START + 71:x}: 90 nop\n{START + 80:x}: callq 0x{START:x}\n")
        for offset, expected in ((69, 64), (71, 69), (68, None), (70, None), (72, None), (85, None)):
            with self.subTest(offset=offset):
                native = sampled.NativeCaller(RUNTIME + offset, IMAGE_UUID, "x86_64", LOAD)
                report = self.resolve(architecture="x86_64", caller_context_weights={RUNTIME: {native: 30}})
                context = report.sites[0].caller_contexts[0]
                self.assertEqual(context.callsite_address, hex(START + expected) if expected is not None else "")
                self.assertEqual(report.contextual_sample_weight, 30 if expected is not None else 0)
                self.assertEqual(report.sites[0].instruction, "nop")

    def test_partial_caller_chain_supplies_context_not_invented_inner_source(self):
        self.asm = (f"{START:x} <OUTLINED_FUNCTION_84>:\n{START:x}: ldrb w15, [x20]\n"
                    f"{START + 64:x} <decode>:\n{START + 64:x}: bl 0x{START:x}\n")
        self.symbolizer_output = "\n".join((
            json.dumps({"Address": hex(START), "Symbol": [frame("OUTLINED_FUNCTION_84", "lz4.c", 0)]}),
            json.dumps({"Address": hex(START + 64), "Symbol": [
                frame("LZ4_decompress_generic", "lz4.c", 0),
                frame("LZ4_decompress_safe", "lz4.c", 2571)]}),
        ))
        native = sampled.NativeCaller(RUNTIME + 68, IMAGE_UUID, "arm64", LOAD)
        report = self.resolve(caller_context_weights={RUNTIME: {native: 30}})
        site = report.sites[0]
        context = site.caller_contexts[0]
        self.assertEqual([f.line for f in context.inline_frames], [0, 2571])
        self.assertEqual(context.source_status, "partial")
        self.assertIn("incomplete", context.unavailable_reason)
        self.assertEqual(report.contextual_sample_weight, 30)
        self.assertEqual((report.source_sample_weight, report.inline_sample_weight), (0, 0))
        self.assertEqual(site.inline_frames[0].line, 0)

    def test_all_native_callers_survive_bounded_symbolizer_batches(self):
        contents = bytearray(macho_bytes())
        struct.pack_into("<Q", contents, 32 + 72 + 40, 0x1000)
        self.binary.write_bytes(contents)
        callsites = [START + 64 + index * 4 for index in range(600)]
        self.asm = (f"{START:x} <helper>:\n{START:x}: nop\n{START + 64:x} <caller>:\n"
                    + "".join(f"{address:x}: bl 0x{START:x}\n" for address in callsites))
        contexts = {sampled.NativeCaller(address - TEXT + LOAD + 4, IMAGE_UUID, "arm64", LOAD): 1
                    for address in callsites}
        report = self.resolve({RUNTIME: 600}, total_sample_weight=1200,
                              caller_context_weights={RUNTIME: contexts})
        actual = report.sites[0].caller_contexts
        self.assertEqual({c.callsite_address for c in actual}, {hex(address) for address in callsites})
        self.assertTrue(all(c.inline_frames[0].line == 42 and c.sample_weight == 1 for c in actual))
        self.assertEqual(report.contextual_sample_weight, 600)
        self.assertEqual(report.mapped_sample_weight, 600)
        self.assertEqual(sum(c.sample_weight for c in actual), report.sites[0].sample_weight)
        self.assertEqual(sum(command[0].endswith("llvm-objdump") for command, _ in self.calls), 1)
        batches = [kwargs["input"].splitlines() for command, kwargs in self.calls
                   if command[0].endswith("llvm-symbolizer")]
        self.assertTrue(all(len(batch) <= 256 for batch in batches))

    def test_caller_dwarf_rejects_mismatched_selected_artifact_without_fallback(self):
        self.asm = (f"{START:x} <helper>:\n{START:x}: nop\n"
                    f"{START + 64:x} <caller>:\n{START + 64:x}: bl 0x{START:x}\n")
        debug = self.binary.parent / "wrong.dwarf"
        debug.write_bytes(dsym_bytes(image_uuid="00000000-0000-0000-0000-000000000001"))
        native = sampled.NativeCaller(RUNTIME + 68, IMAGE_UUID, "arm64", LOAD)
        report = self.resolve(debug_file=debug, caller_context_weights={RUNTIME: {native: 30}})
        context = report.sites[0].caller_contexts[0]
        self.assertEqual(context.callsite_address, hex(START + 64))
        self.assertEqual(context.inline_frames, [])
        self.assertEqual(context.source_status, "unavailable")
        self.assertIn("debug artifact rejected", context.unavailable_reason)
        self.assertFalse(any(command[0].endswith("llvm-symbolizer") for command, _ in self.calls))

    def test_ambiguous_x86_call_boundaries_fail_closed(self):
        self.binary.write_bytes(macho_bytes("x86_64"))
        self.asm = (f"{START:x} <helper>:\n{START:x}: 90 nop\n"
                    f"{START + 64:x} <caller>:\n{START + 64:x}: e8 bb ff ff ff callq 0x{START:x}\n"
                    f"{START + 67:x}: ff d0 callq *%rax\n")
        native = sampled.NativeCaller(RUNTIME + 69, IMAGE_UUID, "x86_64", LOAD)
        report = self.resolve(architecture="x86_64", caller_context_weights={RUNTIME: {native: 30}})
        context = report.sites[0].caller_contexts[0]
        self.assertEqual(context.callsite_address, "")
        self.assertEqual(context.inline_frames, [])
        self.assertIn("No verified call", context.unavailable_reason)

    def test_foreign_caller_identity_cannot_borrow_selected_dwarf(self):
        self.asm = f"{START:x} <helper>:\n{START:x}: bl 0x{START:x}\n"
        for native in (
            sampled.NativeCaller(RUNTIME + 4, "00000000-0000-0000-0000-000000000001", "arm64", LOAD),
            sampled.NativeCaller(RUNTIME + 4, IMAGE_UUID, "x86_64", LOAD),
            sampled.NativeCaller(RUNTIME + 4, IMAGE_UUID, "arm64", LOAD + 4096),
            sampled.NativeCaller(None, IMAGE_UUID, "arm64", LOAD),
            sampled.NativeCaller(-1, IMAGE_UUID, "arm64", LOAD),
            sampled.NativeCaller(unavailable_reason="Unjoined physical caller"),
        ):
            with self.subTest(native=native):
                report = self.resolve(caller_context_weights={RUNTIME: {native: 30}})
                context = report.sites[0].caller_contexts[0]
                self.assertIsNone(context.instruction)
                self.assertEqual(context.inline_frames, [])
                self.assertTrue(context.unavailable_reason)
                self.assertEqual(report.contextual_sample_weight, 0)

    def test_caller_dwarf_failure_preserves_verified_call_but_not_source_coverage(self):
        self.asm = (f"{START:x} <helper>:\n{START:x}: nop\n"
                    f"{START + 64:x} <caller>:\n{START + 64:x}: bl 0x{START:x}\n")
        self.symbolizer_output = "\n".join((
            json.dumps({"Address": hex(START), "Symbol": self.inline}),
            json.dumps({"Address": hex(START + 64), "Error": "missing DWARF", "Symbol": []}),
        ))
        native = sampled.NativeCaller(RUNTIME + 68, IMAGE_UUID, "arm64", LOAD)
        report = self.resolve(caller_context_weights={RUNTIME: {native: 30}})
        context = report.sites[0].caller_contexts[0]
        self.assertEqual(context.callsite_address, hex(START + 64))
        self.assertTrue(context.instruction.startswith("bl "))
        self.assertEqual(context.inline_frames, [])
        self.assertIn("missing DWARF", context.unavailable_reason)
        self.assertEqual(report.contextual_sample_weight, 0)
        self.assertEqual(report.source_sample_weight, 30)

    def test_context_weight_gaps_are_explicit_and_excess_is_rejected(self):
        native = sampled.NativeCaller(unavailable_reason="missing raw caller")
        report = self.resolve(caller_context_weights={RUNTIME: {native: 10}})
        self.assertEqual([c.sample_weight for c in report.sites[0].caller_contexts], [10, 20])
        self.assertTrue(all(c.unavailable_reason for c in report.sites[0].caller_contexts))
        for contexts in ({RUNTIME: {native: 31}}, {RUNTIME: {native: float("nan")}},
                         {RUNTIME + 4: {native: 1}}):
            with self.subTest(contexts=contexts), self.assertRaises(ValueError):
                self.resolve(caller_context_weights=contexts)

    def test_aslr_exact_release_instruction_and_workload_denominator(self):
        report = self.resolve({RUNTIME + 12: 30.0, RUNTIME: 10.0, LOAD + 0x3000: 60.0})
        self.assertTrue(report.available)
        self.assertEqual(report.mapped_sample_weight, 40.0)
        self.assertEqual([site.sample_weight for site in report.sites], [60.0, 30.0, 10.0])
        site = report.sites[1]
        self.assertEqual(site.runtime_address, hex(RUNTIME + 12))
        self.assertEqual(site.object_address, hex(START + 12))
        self.assertEqual(site.instruction, "add\tx0, x0, #0x3")
        self.assertEqual(site.sample_pct, 30.0)
        self.assertEqual(site.symbol, "inner")
        self.assertEqual([item.address for item in site.context], [hex(START + i * 4) for i in range(1, 6)])
        self.assertIn("outside", report.sites[0].unavailable_reason)
        self.assertEqual(report.artifact_sha256, hashlib.sha256(self.binary.read_bytes()).hexdigest())
        self.assertEqual(report.to_dict()["sites"][1]["inline_frames"][1]["file"], "bench.rs")
        self.assertEqual(report.source_sample_weight, 40.0)
        self.assertEqual(report.inline_sample_weight, 40.0)
        self.assertEqual(site.symbolizer, "llvm-symbolizer")
        self.assertEqual(site.source_status, "available")

    def test_all_pcs_and_repeated_inline_frames_survive_without_eight_cap(self):
        self.inline = [frame("recursive", f"source{i}.rs", i + 1, i) for i in range(13)]
        weights = {RUNTIME + 4 * i: float(i + 1) for i in range(12)}
        report = self.resolve(weights, total_sample_weight=156.0)
        self.assertEqual({site.runtime_address for site in report.sites}, {hex(address) for address in weights})
        self.assertEqual(report.mapped_sample_weight, 78.0)
        self.assertEqual(report.source_sample_weight, 78.0)
        self.assertEqual(report.inline_sample_weight, 78.0)
        for site in report.sites:
            self.assertEqual([f.file for f in site.inline_frames], [f"source{i}.rs" for i in range(13)])
            self.assertEqual([f.function for f in site.inline_frames], ["recursive"] * 13)
            self.assertEqual(site.sample_pct, 100 * site.sample_weight / 156)
            index = (int(site.object_address, 16) - START) // 4
            self.assertEqual(site.instruction, f"add\tx0, x0, #0x{index:x}")

    def test_symbolizer_records_join_by_address(self):
        self.symbolizer_output = "\n".join(json.dumps({"Address": hex(START + offset), "Symbol": [frame(name)]})
                                           for offset, name in ((4, "second"), (0, "first")))
        report = self.resolve({RUNTIME: 2.0, RUNTIME + 4: 1.0})
        self.assertEqual([site.symbol for site in report.sites], ["first", "second"])

    def test_identity_uuid_mismatch_fails_closed_before_tools(self):
        report = self.resolve(image_uuid="11111111-1111-1111-1111-111111111111")
        self.assertFalse(report.available)
        self.assertIn("UUID mismatch", report.unavailable_reason)
        self.assertIsNone(report.sites[0].instruction)
        self.assertEqual(report.sites[0].object_address, "")
        self.assertEqual(self.calls, [])

    def test_architecture_mismatch_fails_closed(self):
        for architecture in ("x86_64", "arm64e", "aarch64", "riscv64"):
            with self.subTest(architecture=architecture):
                report = self.resolve(architecture=architecture)
                self.assertFalse(report.available)
                self.assertIn("architecture", report.unavailable_reason)
                self.assertIsNone(report.sites[0].instruction)
        self.assertEqual(self.calls, [])

    def test_identity_normalizes_uuid_and_ignores_copied_filename(self):
        report = self.resolve(image_uuid=IMAGE_UUID.replace("-", "").lower())
        self.assertTrue(report.available)
        self.assertEqual(report.image_uuid, IMAGE_UUID)
        self.assertEqual(sampled.read_artifact_identity(self.binary, "arm64"), (IMAGE_UUID, TEXT))

    def test_unsupported_or_truncated_artifact_is_not_disassembled(self):
        for contents in (b"\x7fELF" + b"\0" * 64, b"\xcf\xfa\xed\xfe", b"", macho_bytes()[:100]):
            with self.subTest(contents=contents[:4]):
                self.binary.write_bytes(contents)
                report = self.resolve()
                self.assertFalse(report.available)
                self.assertIn("Artifact identity unavailable", report.unavailable_reason)
        self.assertEqual(self.calls, [])

    def test_missing_artifact_and_invalid_uuid_are_explicit(self):
        self.binary.unlink()
        report = self.resolve()
        self.assertFalse(report.available)
        self.assertIn("Artifact identity unavailable", report.unavailable_reason)
        report = self.resolve(image_uuid="")
        self.assertIn("UUID", report.unavailable_reason)
        self.assertEqual(self.calls, [])

    def test_zero_samples_and_unmapped_samples_do_not_invoke_tools(self):
        for weights in ({}, {0: 0.0}, {LOAD + 0x1100: 10.0}):
            with self.subTest(weights=weights):
                report = self.resolve(weights, total_sample_weight=0.0)
                self.assertFalse(report.available)
                self.assertEqual(report.mapped_sample_weight, 0.0)
                self.assertEqual({site.runtime_address for site in report.sites}, {hex(address) for address in weights})
                self.assertTrue(report.unavailable_reason)
                self.assertTrue(all(site.sample_pct == 0.0 for site in report.sites))
        self.assertEqual(self.calls, [])

    def test_zero_weight_real_pc_has_evidence_without_division_by_zero(self):
        report = self.resolve({RUNTIME: 0.0}, total_sample_weight=0.0)
        self.assertTrue(report.available)
        self.assertEqual(report.mapped_sample_weight, 0.0)
        self.assertEqual(report.sites[0].sample_pct, 0.0)
        self.assertEqual(report.sites[0].instruction, "add\tx0, x0, #0x0")

    def test_nonboundary_pc_never_uses_nearest_instruction(self):
        for architecture in ("arm64", "x86_64"):
            with self.subTest(architecture=architecture):
                self.binary.write_bytes(macho_bytes(architecture))
                report = self.resolve({RUNTIME + 1: 80.0, RUNTIME + 4: 20.0}, architecture=architecture)
                self.assertEqual(report.mapped_sample_weight, 20.0)
                missing, exact = report.sites
                self.assertIsNone(missing.instruction)
                self.assertEqual(missing.context, [])
                self.assertIn("exact instruction boundary", missing.unavailable_reason)
                self.assertEqual(exact.instruction, "add\tx0, x0, #0x1")
                self.assertEqual(report.source_sample_weight, 20.0)
                self.assertEqual(report.inline_sample_weight, 20.0)

    def test_context_does_not_cross_function_boundaries(self):
        report = self.resolve({RUNTIME + 60: 2.0, RUNTIME + 64: 1.0})
        self.assertEqual([item.address for item in report.sites[0].context],
                         [hex(START + offset) for offset in (52, 56, 60)])
        self.assertEqual([item.address for item in report.sites[1].context], [hex(START + 64)])

    def test_unknown_opcode_and_embedded_data_are_not_instructions(self):
        report = self.resolve({RUNTIME + 68: 2.0, RUNTIME + 72: 1.0})
        self.assertFalse(report.available)
        self.assertEqual(report.mapped_sample_weight, 0.0)
        self.assertTrue(all(site.instruction is None for site in report.sites))

    def test_missing_objdump_retains_dwarf_but_not_mapped_instruction_weight(self):
        self.tools.remove("llvm-objdump")
        report = self.resolve()
        self.assertFalse(report.available)
        self.assertEqual(report.mapped_sample_weight, 0.0)
        self.assertIn("llvm-objdump", report.unavailable_reason)
        self.assertEqual(report.sites[0].inline_frames[0].function, "inner")
        self.assertIsNone(report.sites[0].instruction)
        self.assertEqual(report.source_sample_weight, 0.0)
        self.assertEqual(report.inline_sample_weight, 0.0)

    def test_missing_symbolizer_retains_exact_assembly_and_warns(self):
        self.tools.remove("llvm-symbolizer")
        report = self.resolve()
        self.assertTrue(report.available)
        self.assertEqual(report.mapped_sample_weight, 30.0)
        self.assertEqual(report.sites[0].symbol, "release_outer")
        self.assertEqual(report.sites[0].inline_frames, [])
        self.assertIn("DWARF", report.sites[0].unavailable_reason)
        self.assertTrue(any("llvm-symbolizer" in warning for warning in report.warnings))
        self.assertEqual(report.source_sample_weight, 0.0)
        self.assertEqual(report.inline_sample_weight, 0.0)
        self.assertEqual(report.sites[0].symbolizer, "")
        self.assertEqual(report.sites[0].source_status, "unavailable")

    def test_missing_both_tools_is_not_synthetic_evidence(self):
        self.tools.clear()
        report = self.resolve()
        self.assertFalse(report.available)
        self.assertIsNone(report.sites[0].instruction)
        self.assertEqual(report.sites[0].inline_frames, [])
        self.assertEqual(self.calls, [])

    def test_missing_or_partial_dwarf_is_explicit_and_preserves_all_rows(self):
        for chain in ([], [frame("outer", "", 0)], [frame(), frame("outer", "??", 0)]):
            with self.subTest(chain=chain):
                self.inline = chain
                report = self.resolve()
                self.assertTrue(report.available)
                self.assertEqual([f.function for f in report.sites[0].inline_frames], [f["FunctionName"] for f in chain])
                self.assertIn("missing or incomplete", report.sites[0].unavailable_reason)
                self.assertTrue(any("DWARF" in warning for warning in report.warnings))

    def test_missing_symbolizer_record_does_not_borrow_neighbor(self):
        self.symbolizer_output = json.dumps({"Address": hex(START), "Symbol": [frame("first")]})
        report = self.resolve({RUNTIME: 2.0, RUNTIME + 4: 1.0})
        self.assertEqual(report.sites[0].symbol, "first")
        self.assertEqual(report.sites[1].inline_frames, [])
        self.assertIn("no DWARF evidence", report.sites[1].unavailable_reason)

    def test_invalid_symbolizer_json_preserves_only_proven_assembly(self):
        for text in ("not json", json.dumps({"Symbol": []}),
                     json.dumps({"Address": hex(START + 4), "Symbol": [frame("wrong")]}),
                     json.dumps({"Address": hex(START), "Symbol": [frame(line="bad")]})):
            with self.subTest(text=text):
                self.symbolizer_output = text
                report = self.resolve()
                self.assertTrue(report.available)
                self.assertEqual(report.sites[0].inline_frames, [])
                self.assertIn("Invalid llvm-symbolizer output", report.sites[0].unavailable_reason)

    def test_tool_os_errors_and_timeouts_are_unavailable(self):
        for error in (FileNotFoundError("tool removed"), subprocess.TimeoutExpired("llvm-objdump", 30)):
            with self.subTest(error=error):
                self.tool_error = error
                report = self.resolve()
                self.assertFalse(report.available)
                self.assertEqual(report.mapped_sample_weight, 0.0)
                self.assertIn("unavailable", report.unavailable_reason)
                self.assertTrue(report.warnings)

    def test_failed_tools_cannot_publish_partial_stdout_as_evidence(self):
        with patch.object(sampled.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, self.asm, "bad artifact")):
            report = self.resolve()
        self.assertFalse(report.available)
        self.assertIn("bad artifact", report.unavailable_reason)
        self.assertIsNone(report.sites[0].instruction)

    def test_atos_complete_chain_recovers_missing_llvm_debug_map(self):
        self.inline = [frame("decoded::compress", "", 0)]
        self.tools.add("atos")
        self.atos_chain = [
            "raw_index (in release) (/project/RangeFrom.rs:544)",
            "raw_index (in release) (/project/index.rs:19)",
            "raw_read32 (in release) (/project/matchfind.rs:9)",
            "raw_search (in release) (/project/hc.rs:369)",
            "raw_compress (in release) (/project/hc.rs:486)",
        ]
        report = self.resolve()
        self.assertEqual([f.function for f in report.sites[0].inline_frames],
                         ["decoded::index", "decoded::index", "decoded::read32",
                          "decoded::search", "decoded::compress"])
        self.assertEqual([f.line for f in report.sites[0].inline_frames], [544, 19, 9, 369, 486])
        self.assertEqual(report.sites[0].unavailable_reason, "")
        self.assertEqual(report.mapped_sample_weight, 30.0)
        self.assertEqual(report.sites[0].symbolizer, "atos")
        self.assertEqual(report.sites[0].source_status, "available")
        self.assertEqual(report.source_sample_weight, 30.0)
        self.assertEqual(report.inline_sample_weight, 30.0)

    def test_atos_retains_more_than_eight_pcs_and_frames_across_bounded_batches(self):
        self.inline = [frame("decoded::recur", "", 0)]
        self.tools.add("atos")
        self.atos_chain = [f"raw_recur (in release) (/project/depth{i}.rs:{i + 1})" for i in range(14)]
        # These distinct unaligned PCs still need symbolization, not invented ASM.
        weights = {RUNTIME + i: 1.0 for i in range(600)}
        # Extend the fixture's executable section so all requested PCs belong.
        contents = bytearray(macho_bytes())
        struct.pack_into("<Q", contents, 32 + 72 + 40, 0x1000)
        self.binary.write_bytes(contents)
        report = self.resolve(weights, total_sample_weight=1200.0)
        self.assertEqual({site.runtime_address for site in report.sites}, {hex(address) for address in weights})
        for site in report.sites:
            self.assertEqual([f.file for f in site.inline_frames], [f"/project/depth{i}.rs" for i in range(14)])
            self.assertEqual(site.sample_pct, 100 / 1200)
        # Assert the consumer evidence covers each real PC, not only the first batch.
        self.assertEqual(report.sites[-1].inline_frames[-1].line, 14)

    def test_atos_partial_group_does_not_contaminate_next_pc(self):
        self.inline = [frame("decoded::outer", "", 0)]
        self.tools.add("atos")
        self.atos_output = (
            "raw_outer (in release) (/project/hc.rs:0)\n\x1f\n"
            "raw_inner (in release) (/project/inner.rs:7)\n"
            "raw_outer (in release) (/project/outer.rs:12)\n\x1f\n"
        )
        report = self.resolve({RUNTIME: 2.0, RUNTIME + 4: 1.0})
        self.assertIn("incomplete", report.sites[0].unavailable_reason)
        self.assertEqual(report.sites[1].unavailable_reason, "")
        self.assertEqual([f.function for f in report.sites[1].inline_frames], ["decoded::inner", "decoded::outer"])
        self.assertEqual(report.sites[0].inline_frames[0].file, "/project/hc.rs")

    def test_atos_missing_extra_or_unterminated_groups_fail_closed(self):
        self.inline = [frame("llvm_outer", "", 0)]
        self.tools.add("atos")
        group = "raw_wrong (in release) (/project/wrong.rs:88)\n\x1f\n"
        for output in (group, group * 3, group + "raw_unterminated (in release) (/file.rs:1)"):
            with self.subTest(output=output):
                self.atos_output = output
                report = self.resolve({RUNTIME: 2.0, RUNTIME + 4: 1.0})
                for site in report.sites:
                    self.assertEqual([f.function for f in site.inline_frames], ["llvm_outer"])
                    self.assertIn("group", site.unavailable_reason)
                self.assertEqual(report.mapped_sample_weight, 3.0)

    def test_atos_failed_process_cannot_publish_partial_chains(self):
        self.inline = [frame("llvm_outer", "", 0)]
        self.tools.add("atos")
        self.atos_status = 1
        report = self.resolve()
        self.assertEqual([f.function for f in report.sites[0].inline_frames], ["llvm_outer"])
        self.assertIn("debug map", report.sites[0].unavailable_reason)
        self.assertEqual(report.mapped_sample_weight, 30.0)

    def test_atos_empty_and_malformed_groups_remain_explicit(self):
        self.inline = []
        self.tools.add("atos")
        self.atos_output = (
            "\n\x1f\n"
            "unrecognized frame syntax\nraw_known (in release) (/project/known.rs:5)\n\x1f\n"
        )
        report = self.resolve({RUNTIME: 2.0, RUNTIME + 4: 1.0})
        self.assertEqual(report.sites[0].inline_frames, [])
        self.assertIn("incomplete", report.sites[0].unavailable_reason)
        self.assertEqual(report.sites[1].inline_frames[0].function, "decoded::known")
        self.assertIn("unrecognized frame", report.sites[1].unavailable_reason)

    def test_atos_does_not_replace_complete_llvm_chain(self):
        self.tools.add("atos")
        report = self.resolve()
        self.assertEqual([f.function for f in report.sites[0].inline_frames], ["inner", "release_outer"])
        self.assertEqual(report.sites[0].unavailable_reason, "")

    def test_atos_recovers_when_llvm_symbolizer_is_unavailable(self):
        self.tools.remove("llvm-symbolizer")
        self.tools.add("atos")
        report = self.resolve()
        self.assertEqual([f.function for f in report.sites[0].inline_frames], ["decoded::inner", "decoded::outer"])
        self.assertEqual(report.sites[0].unavailable_reason, "")

    def test_negative_slide_is_normalized_without_unsigned_wraparound(self):
        low_load = 0x1000
        report = self.resolve({low_load + 0x1000: 1.0}, runtime_load_address=low_load)
        self.assertTrue(report.available)
        self.assertEqual(report.sites[0].object_address, hex(START))

    def test_partially_stripped_function_does_not_share_exported_context(self):
        self.tools.remove("llvm-symbolizer")
        self.asm = (f"{START:016x} <exported>:\n"
                    f"{START + 56:x}:\tadd\tx0, x0, #1\n"
                    f"{START + 60:x}:\tret\n"
                    f"{START + 64:x}:\tadd\tx1, x1, #1\n"
                    f"{START + 68:x}:\tret\n")
        report = self.resolve({RUNTIME + 60: 2.0, RUNTIME + 64: 1.0})
        self.assertEqual([item.address for item in report.sites[0].context],
                         [hex(START + 56), hex(START + 60)])
        self.assertEqual([item.address for item in report.sites[1].context], [hex(START + 64)])
        self.assertEqual(report.sites[1].symbol, "")

    def test_without_function_ranges_even_named_symbols_have_no_neighbors(self):
        self.binary.write_bytes(macho_bytes(function_starts=False))
        report = self.resolve({RUNTIME + 60: 1.0})
        self.assertEqual([item.address for item in report.sites[0].context], [hex(START + 60)])

    def test_shorter_atos_chain_cannot_erase_llvm_inline_ancestry(self):
        self.inline = [frame("decoded::inner", "/project/inner.rs", 10), frame("decoded::outer", "", 0)]
        self.tools.add("atos")
        self.atos_chain = ["raw_outer (in release) (/project/outer.rs:20)"]
        report = self.resolve()
        self.assertEqual([f.function for f in report.sites[0].inline_frames],
                         ["decoded::inner", "decoded::outer"])
        self.assertEqual(report.sites[0].inline_frames[0].line, 10)
        self.assertIn("ancestry", report.sites[0].unavailable_reason)
        self.assertEqual(report.sites[0].symbolizer, "llvm-symbolizer")
        self.assertEqual(report.sites[0].source_status, "partial")

    def test_incompatible_atos_chain_cannot_erase_known_source_frame(self):
        self.inline = [frame("decoded::inner", "/project/inner.rs", 10), frame("decoded::outer", "", 0)]
        self.tools.add("atos")
        self.atos_chain = ["raw_inner (in release) (/project/inner.rs:99)",
                           "raw_outer (in release) (/project/outer.rs:20)"]
        report = self.resolve()
        self.assertEqual([f.line for f in report.sites[0].inline_frames], [10, 0])
        self.assertIn("ancestry", report.sites[0].unavailable_reason)

    def test_compatible_atos_extension_keeps_supplied_location_columns(self):
        self.inline = [frame("decoded::inner", "/project/inner.rs", 10, 3), frame("decoded::outer", "", 0, 0)]
        self.tools.add("atos")
        self.atos_chain = ["raw_inner (in release) (/project/inner.rs:10)",
                           "raw_outer (in release) (/project/outer.rs:20)"]
        report = self.resolve()
        self.assertEqual([f.line for f in report.sites[0].inline_frames], [10, 20])
        self.assertEqual(report.sites[0].inline_frames[0].column, 3)
        self.assertEqual(report.sites[0].unavailable_reason, "")

    def test_stripped_section_heading_does_not_claim_function_context(self):
        self.tools.remove("llvm-symbolizer")
        self.asm = (f"Disassembly of section __TEXT,__text:\n{START:016x} <__text>:\n"
                    f"{START:x}:\tret\n{START + 4:x}:\tadd\tx0, x0, #1\n")
        report = self.resolve()
        self.assertEqual(report.sites[0].instruction, "ret")
        self.assertEqual(report.sites[0].symbol, "")
        self.assertEqual([item.address for item in report.sites[0].context], [hex(START)])

    def test_universal_artifact_selects_exact_architecture_slice(self):
        arm = macho_bytes(stubs=True)
        intel_uuid = "11111111-1111-1111-1111-111111111111"
        intel = macho_bytes("x86_64", intel_uuid)
        header = struct.pack(">II", 0xCAFEBABE, 2)
        entries = (struct.pack(">IIIII", 0x01000007, 3, 0x1000, len(intel), 12) +
                   struct.pack(">IIIII", 0x0100000C, 0, 0x3000, len(arm), 12))
        universal = (header + entries).ljust(0x1000, b"\0") + intel
        universal = universal.ljust(0x3000, b"\0") + arm
        self.binary.write_bytes(universal)
        self.assertEqual(sampled.read_artifact_identity(self.binary, "arm64"), (IMAGE_UUID, TEXT))
        self.assertEqual(sampled.read_artifact_identity(self.binary, "x86_64"), (intel_uuid, TEXT))
        self.tools.remove("llvm-symbolizer")
        self.asm += (f"Disassembly of section __TEXT,__stubs:\n{START + 256:016x} <__stubs>:\n"
                     f"{START + 256:x}:\tadrp\tx16, 0x100004000\n"
                     f"{START + 260:x}:\tldr\tx16, [x16]\n"
                     f"{START + 264:x}:\tbr\tx16\n")
        report = self.resolve({RUNTIME + 4: 2.0, RUNTIME + 256: 1.0})
        self.assertTrue(report.available)
        self.assertEqual(report.mapped_sample_weight, 3.0)
        self.assertEqual(report.sites[0].symbol, "release_outer")
        self.assertEqual([item.address for item in report.sites[0].context],
                         [hex(START + offset) for offset in (0, 4, 8, 12)])
        self.assertEqual(report.sites[1].instruction, "adrp\tx16, 0x100004000")
        self.assertEqual([item.address for item in report.sites[1].context], [hex(START + 256)])
        self.assertFalse(self.resolve(architecture="x86_64").available)
        with self.assertRaisesRegex(ValueError, "architecture"):
            sampled.read_artifact_identity(self.binary, "arm64e")

    def make_dsym(self, *, adjacent=False, members=None):
        bundle = Path(f"{self.binary}.dSYM") if adjacent else self.binary.parent / "original-name.dSYM"
        directory = bundle / "Contents" / "Resources" / "DWARF"
        directory.mkdir(parents=True, exist_ok=True)
        for name, contents in (members if members is not None else {"original-name": dsym_bytes()}).items():
            (directory / name).write_bytes(contents)
        return bundle

    def test_copied_executable_with_explicit_dsym_selects_by_identity(self):
        bundle = self.make_dsym(members={
            "unrelated": dsym_bytes("x86_64"),
            "other-build": dsym_bytes(image_uuid="11111111-1111-1111-1111-111111111111"),
            "original-name": dsym_bytes(),
        })
        report = self.resolve(debug_file=bundle)
        dwarf = bundle / "Contents" / "Resources" / "DWARF" / "original-name"
        self.assertTrue(report.available)
        self.assertEqual(report.sites[0].instruction, "add\tx0, x0, #0x0")
        self.assertEqual(report.debug_artifact_path, str(dwarf))
        self.assertEqual(report.debug_artifact_sha256, hashlib.sha256(dwarf.read_bytes()).hexdigest())
        self.assertEqual(report.debug_image_uuid, IMAGE_UUID)
        self.assertEqual(report.source_sample_weight, 30.0)
        objdump, symbolizer = self.calls
        self.assertEqual(objdump[0][-1], str(self.binary))
        self.assertIn(f"--obj={dwarf}", symbolizer[0])
        self.assertIn("--default-arch=arm64", symbolizer[0])
        self.assertEqual(symbolizer[1]["input"], f"{hex(START)}\n")

    def test_explicit_debug_file_supports_exact_architectures(self):
        dwarf = self.binary.parent / "release.dwarf"
        for architecture in ("arm64", "arm64e", "x86_64", "x86_64h"):
            with self.subTest(architecture=architecture):
                self.binary.write_bytes(macho_bytes(architecture))
                dwarf.write_bytes(dsym_bytes(architecture))
                self.calls.clear()
                report = self.resolve(debug_file=dwarf, architecture=architecture)
                self.assertTrue(report.available)
                self.assertEqual(report.debug_image_uuid, IMAGE_UUID)
                self.assertEqual(report.sites[0].source_status, "available")
                self.assertIn(f"--default-arch={architecture}", self.calls[-1][0])

    def test_adjacent_dsym_is_discovered_but_unrelated_bundle_is_not(self):
        unrelated = self.make_dsym()
        report = self.resolve()
        self.assertEqual(report.debug_artifact_path, "")
        self.assertIn(f"--obj={self.binary}", self.calls[-1][0])
        adjacent = self.make_dsym(adjacent=True)
        report = self.resolve()
        self.assertEqual(report.debug_artifact_path,
                         str(adjacent / "Contents" / "Resources" / "DWARF" / "original-name"))
        self.assertNotIn(str(unrelated), report.debug_artifact_path)

    def test_rejected_debug_selection_preserves_assembly_without_fallback(self):
        dwarf = self.binary.parent / "release.dwarf"
        self.tools.add("atos")
        cases = (
            (dsym_bytes(image_uuid="11111111-1111-1111-1111-111111111111"), "UUID mismatch"),
            (dsym_bytes("arm64e"), "architecture mismatch"),
            (b"not Mach-O", "malformed"),
            (None, "missing"),
        )
        for contents, expected in cases:
            with self.subTest(expected=expected):
                if contents is None:
                    dwarf.unlink()
                else:
                    dwarf.write_bytes(contents)
                self.calls.clear()
                report = self.resolve(debug_file=dwarf)
                self.assertTrue(report.available)
                self.assertEqual(report.mapped_sample_weight, 30.0)
                self.assertEqual(report.source_sample_weight, 0.0)
                self.assertEqual(report.inline_sample_weight, 0.0)
                self.assertEqual(report.sites[0].inline_frames, [])
                self.assertEqual(report.sites[0].symbolizer, "")
                self.assertIn(expected, report.sites[0].unavailable_reason)
                self.assertTrue(any("fallback is disabled" in warning for warning in report.warnings))
                self.assertEqual([Path(command[0]).name for command, _ in self.calls], ["llvm-objdump"])

    def test_explicit_invalid_debug_does_not_use_matching_adjacent_bundle(self):
        self.make_dsym(adjacent=True)
        report = self.resolve(debug_file=self.binary.parent / "missing.dwarf")
        self.assertTrue(report.available)
        self.assertEqual(report.sites[0].inline_frames, [])
        self.assertIn("rejected", report.sites[0].unavailable_reason)

    def test_bundle_ambiguity_malformed_or_missing_members_fail_closed(self):
        other_uuid = "11111111-1111-1111-1111-111111111111"
        cases = (
            ({"first": dsym_bytes(), "second": dsym_bytes()}, "Ambiguous"),
            ({"valid": dsym_bytes(), "broken": b"bad"}, "malformed"),
            ({"other": dsym_bytes(image_uuid=other_uuid)}, "UUID mismatch"),
            ({"other": dsym_bytes("x86_64")}, "architecture mismatch"),
            ({}, "no DWARF members"),
        )
        for index, (members, expected) in enumerate(cases):
            with self.subTest(expected=expected):
                bundle = self.binary.parent / f"case-{index}.dSYM"
                directory = bundle / "Contents" / "Resources" / "DWARF"
                directory.mkdir(parents=True)
                for name, contents in members.items():
                    (directory / name).write_bytes(contents)
                self.calls.clear()
                report = self.resolve(debug_file=bundle)
                self.assertTrue(report.available)
                self.assertEqual(report.sites[0].inline_frames, [])
                self.assertIn(expected, report.sites[0].unavailable_reason)
                self.assertEqual([Path(command[0]).name for command, _ in self.calls], ["llvm-objdump"])
        missing = self.binary.parent / "missing-members.dSYM"
        missing.mkdir()
        report = self.resolve(debug_file=missing)
        self.assertTrue(report.available)
        self.assertIn("rejected", report.sites[0].unavailable_reason)
        self.assertEqual(report.sites[0].inline_frames, [])

    def test_invalid_adjacent_debug_artifact_does_not_fall_back(self):
        self.make_dsym(adjacent=True, members={"wrong": dsym_bytes("x86_64")})
        report = self.resolve()
        self.assertTrue(report.available)
        self.assertIn("architecture mismatch", report.sites[0].unavailable_reason)
        self.assertEqual(report.sites[0].inline_frames, [])

    def test_dsym_cannot_be_used_as_executable(self):
        self.binary.write_bytes(dsym_bytes())
        report = self.resolve()
        self.assertFalse(report.available)
        self.assertIn("linked runtime image", report.unavailable_reason)
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ValueError, "linked runtime image"):
            sampled.read_artifact_identity(self.binary, "arm64")

    def test_atos_selected_debug_uses_object_addresses_and_exact_architecture(self):
        architecture = "arm64e"
        self.binary.write_bytes(macho_bytes(architecture))
        dwarf = self.binary.parent / "release.dwarf"
        dwarf.write_bytes(dsym_bytes(architecture))
        self.tools.remove("llvm-symbolizer")
        self.tools.add("atos")
        report = self.resolve(debug_file=dwarf, architecture=architecture)
        self.assertEqual(report.sites[0].symbolizer, "atos")
        self.assertEqual(report.sites[0].source_status, "available")
        command = self.calls[-1][0]
        self.assertEqual(command[command.index("-o") + 1], str(dwarf))
        self.assertEqual(command[command.index("-arch") + 1], architecture)
        self.assertEqual(command[command.index("-l") + 1:], [hex(TEXT), hex(START)])

    def test_source_coverage_uses_innermost_location_and_exact_sites_once(self):
        chains = {
            0: [frame(), frame("outer", "", 0)],
            4: [frame(filename="", line=0), frame("outer", "outer.rs", 8)],
            8: [frame(filename="known.rs", line=0)],
            12: [frame(filename="", line=0)],
            16: [frame()],
            1: [frame(), frame("outer", "outer.rs", 8)],
        }
        weights = {RUNTIME + offset: float(index + 1) for index, offset in enumerate(chains)}
        self.symbolizer_output = "\n".join(json.dumps({"Address": hex(START + offset), "Symbol": chain})
                                           for offset, chain in chains.items())
        report = self.resolve(weights)
        sites = {int(site.object_address, 16) - START: site for site in report.sites}
        self.assertEqual(report.mapped_sample_weight, 15.0)
        self.assertEqual(report.source_sample_weight, 6.0)
        self.assertEqual(report.inline_sample_weight, 3.0)
        self.assertEqual([sites[offset].source_status for offset in (0, 4, 8, 12, 16)],
                         ["partial", "partial", "partial", "unavailable", "available"])
        self.assertTrue(any("source coverage: 6 of 15" in warning for warning in report.warnings))
        self.assertEqual(report.to_dict()["source_sample_weight"], 6.0)

    def test_universal_debug_file_selects_verified_slice_and_rejects_ambiguity(self):
        arm = dsym_bytes()
        intel = dsym_bytes("x86_64", "11111111-1111-1111-1111-111111111111")
        header = struct.pack(">II", 0xCAFEBABE, 2)
        entries = (struct.pack(">IIIII", 0x01000007, 3, 0x1000, len(intel), 12) +
                   struct.pack(">IIIII", 0x0100000C, 0, 0x2000, len(arm), 12))
        universal = ((header + entries).ljust(0x1000, b"\0") + intel).ljust(0x2000, b"\0") + arm
        dwarf = self.binary.parent / "universal.dwarf"
        dwarf.write_bytes(universal)
        report = self.resolve(debug_file=dwarf)
        self.assertEqual(report.debug_image_uuid, IMAGE_UUID)
        self.assertEqual(report.debug_artifact_sha256, hashlib.sha256(universal).hexdigest())
        self.assertEqual(report.sites[0].source_status, "available")
        self.assertIn("--default-arch=arm64", self.calls[-1][0])
        # A duplicate advertised architecture is never chosen by table order.
        contents = bytearray(universal)
        struct.pack_into(">II", contents, 8, 0x0100000C, 0)
        dwarf.write_bytes(contents)
        self.calls.clear()
        report = self.resolve(debug_file=dwarf)
        self.assertTrue(report.available)
        self.assertIn("Ambiguous", report.sites[0].unavailable_reason)
        self.assertEqual(report.sites[0].inline_frames, [])
        self.assertEqual([Path(command[0]).name for command, _ in self.calls], ["llvm-objdump"])

    def test_invalid_weights_do_not_create_nonfinite_percentages(self):
        for weights, total in (({RUNTIME: float("nan")}, 10), ({RUNTIME: -1}, 10),
                               ({RUNTIME: 1}, float("inf")), ({RUNTIME: 1}, -1)):
            with self.subTest(weights=weights, total=total), self.assertRaises(ValueError):
                self.resolve(weights, total_sample_weight=total)


if __name__ == "__main__":
    unittest.main()
