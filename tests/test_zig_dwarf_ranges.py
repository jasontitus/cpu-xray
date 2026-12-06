"""Zig-linked Mach-O may omit LC_FUNCTION_STARTS despite complete DWARF."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cpu_xray import ir_asm_analyzer as analyzer
from cpu_xray import sampled_code as sampled
from cpu_xray import sampled_mca
from cpu_xray.dwarf_ranges import concrete_subprogram_ranges
from test_sampled_code import IMAGE_UUID, LOAD, RUNTIME, START, macho_bytes, dsym_bytes


def definition(start=START, end=START + 16, *, absolute=False, offset=10, tag="subprogram"):
    form = "addr" if absolute else "data4"
    high = end if absolute else end - start
    return (f"0x{offset:08x}: DW_TAG_{tag}\n"
            f"  DW_AT_low_pc [DW_FORM_addr] (0x{start:x})\n"
            f"  DW_AT_high_pc [DW_FORM_{form}] (0x{high:x})\n")


class DwarfRangeParserTests(unittest.TestCase):
    def parse(self, text):
        return concrete_subprogram_ranges(text, [(START, START + 256)])

    def test_absolute_and_offset_high_pc_keep_exact_ends_and_gaps(self):
        text = definition() + definition(START + 64, START + 80, absolute=True, offset=30)
        self.assertEqual(self.parse(text), [(START, START + 16), (START + 64, START + 80)])

    def test_inline_subroutines_do_not_supply_or_conflict_with_native_bounds(self):
        inline = definition(START + 4, START + 12, tag="inlined_subroutine", offset=30)
        self.assertEqual(self.parse(definition() + inline), [(START, START + 16)])
        with self.assertRaisesRegex(ValueError, "No supported"):
            self.parse(inline)

    def test_abstract_origin_does_not_supply_native_bounds(self):
        abstract = "0x0000000a: DW_TAG_subprogram\n  DW_AT_inline [DW_FORM_data1] (DW_INL_inlined)\n"
        with self.assertRaisesRegex(ValueError, "No supported"):
            self.parse(abstract)

    def test_ambiguous_unsupported_and_out_of_section_ranges_fail_closed(self):
        invalid = (
            definition() + definition(offset=30),
            definition() + definition(START + 8, START + 32, offset=30),
            definition(START - 4, START + 16),
            definition(START, START + 260),
            definition(START, START),
            definition().replace("DW_FORM_addr", "DW_FORM_addrx"),
            definition().replace("DW_FORM_data4", "DW_FORM_ref4"),
            definition() + "  DW_AT_declaration [DW_FORM_flag_present] (true)\n",
            definition() + "  DW_AT_low_pc [DW_FORM_addr] (0x100001000)\n",
            "0x0000000a: DW_TAG_subprogram\n  DW_AT_ranges [DW_FORM_sec_offset] (0x0\n [0x100001000, 0x100001010))\n",
            "0x0000000a: DW_TAG_subprogram\n  DW_AT_low_pc [DW_FORM_addr] (0x100001000)\n",
        )
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)


class ZigNativeBoundsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.binary = self.root / "release"
        self.binary.write_bytes(macho_bytes(function_starts=False))
        self.debug = self.root / "release.dwarf"
        self.debug.write_bytes(dsym_bytes())
        self.source = self.root / "work.zig"
        self.source.write_text("pub fn work() void {}\n")
        self.dwarf = definition()
        self.tool_available = True
        self.mutate_dwarf = False
        self.instructions = [(START, "add x0, x0, #1"), (START + 4, "subs x1, x1, #1"),
                             (START + 8, f"b.ne 0x{START:x}"), (START + 12, "ret"),
                             (START + 16, "nop"), (START + 64, "ret")]
        finder = patch.object(analyzer, "_find_llvm_tool", side_effect=self.find_tool)
        runner = patch.object(sampled, "_run_tool", side_effect=self.run_tool)
        finder.start()
        runner.start()
        self.addCleanup(finder.stop)
        self.addCleanup(runner.stop)

    def find_tool(self, name):
        return f"/tools/{name}" if self.tool_available or "dwarfdump" not in name else None

    def run_tool(self, command, **kwargs):
        if "dwarfdump" in command[0]:
            if self.mutate_dwarf:
                self.debug.write_bytes(self.debug.read_bytes() + b"changed")
            return self.dwarf, ""
        if "objdump" in command[0]:
            raw = "" if "--no-show-raw-insn" in command else "d503201f "
            return (f"{START:x} <native_main>:\n" + "".join(
                (f"{address:x} <next>:\n" if address == START + 64 else "")
                + f"{address:x}: {raw}{text}\n" for address, text in self.instructions)), ""
        if "symbolizer" in command[0]:
            return "\n".join(json.dumps({"Address": address, "Symbol": [{
                "FunctionName": "work", "FileName": str(self.source), "Line": 1, "Column": 1,
            }]}) for address in kwargs["input_text"].splitlines()), ""
        return "", "No fallback symbolizer"

    def resolve(self):
        return sampled.resolve_sampled_code(
            self.binary, {RUNTIME + 4: 80, RUNTIME + 16: 20},
            runtime_load_address=LOAD, image_uuid=IMAGE_UUID, architecture="arm64",
            total_sample_weight=100, debug_file=self.debug,
        )

    def test_verified_explicit_bounds_enable_context_and_sampled_cycle_without_gap(self):
        report = self.resolve()
        self.assertTrue(report.available)
        self.assertEqual(report.function_bounds_provenance["ranges"], [(START, START + 16)])
        self.assertEqual([int(i.address, 16) for i in report.sites[0].context],
                         [START, START + 4, START + 8, START + 12])
        self.assertEqual([int(i.address, 16) for i in report.sites[1].context], [START + 16])
        profile = self.root / "profile.json"
        profile.write_text(json.dumps({"mode": "xctrace:instructions", "total_weight": 100,
                                       "sampled_code": report.to_dict()}))
        for require_cycle in (False, True):
            with self.subTest(cycle=require_cycle):
                region = sampled_mca.select_sampled_region(profile, "work", self.source, "aarch64",
                                                          require_cycle=require_cycle)
                self.assertTrue(region.available, region.unavailable_reason)
                self.assertEqual(region.provenance["function_end"], hex(START + 16))
                self.assertNotIn("nop", "\n".join(region.asm_lines))

    def test_missing_or_unsupported_dwarf_does_not_infer_neighbor_symbol_ends(self):
        for dwarf in ("", definition(tag="inlined_subroutine"), definition() + definition(offset=30)):
            with self.subTest(dwarf=dwarf):
                self.dwarf = dwarf
                report = self.resolve()
                self.assertTrue(report.available)
                self.assertFalse(report.function_bounds_provenance["available"])
                self.assertEqual(len(report.sites[0].context), 1)
                self.assertEqual(report.sites[0].instruction, "subs x1, x1, #1")

    def test_missing_tool_keeps_exact_instruction_but_not_inferred_bounds(self):
        self.tool_available = False
        report = self.resolve()
        self.assertTrue(report.available)
        self.assertFalse(report.function_bounds_provenance["available"])
        self.assertEqual(len(report.sites[0].context), 1)

    def test_changed_debug_artifact_cannot_supply_function_bounds(self):
        self.mutate_dwarf = True
        report = self.resolve()
        self.assertFalse(report.function_bounds_provenance["available"])
        self.assertIn("changed during", report.function_bounds_provenance["unavailable_reason"])
        self.assertEqual(len(report.sites[0].context), 1)

    def test_wrong_identity_or_digest_rejects_range_recovery(self):
        with self.binary.open("rb") as stream:
            metadata = sampled._read_image(stream, "arm64")
        for wrong_uuid in (False, True):
            with self.subTest(uuid=wrong_uuid):
                self.debug.write_bytes(dsym_bytes(image_uuid="00000000-0000-0000-0000-000000000001") if wrong_uuid else dsym_bytes())
                digest = hashlib.sha256(self.debug.read_bytes()).hexdigest() if wrong_uuid else "0" * 64
                sampled.populate_dwarf_function_ranges(metadata, self.debug, digest)
                self.assertEqual(metadata.function_ranges, [])
                self.assertFalse(metadata.function_bounds_provenance["available"])


if __name__ == "__main__":
    unittest.main()
