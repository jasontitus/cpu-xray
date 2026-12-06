"""Instruction evidence must survive CLI dispatch and both output formats."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
import unittest
from unittest.mock import patch

from cpu_xray import cli
from cpu_xray.hotspot import HotspotReport
from cpu_xray.sampled_code import (
    AssemblyInstruction,
    CallerContext,
    InlineFrame,
    SampledCodeReport,
    SampledInstruction,
)


def instruction_report():
    # More than eight PCs and frames, including a repeated recursive frame.
    frames = [InlineFrame(f"inline_{i}", "src/kernel.rs", i + 10, i + 1) for i in range(10)]
    frames.insert(1, frames[0])
    sites = [
        SampledInstruction(
            runtime_address=hex(0x104000100 + 4 * i),
            object_address=hex(0x100000100 + 4 * i),
            sample_weight=2.5,
            sample_pct=5.0,
            symbol=f"kernel_{i}",
            instruction="ldr x0, [x1]",
            inline_frames=frames if i == 0 else [],
            context=[
                AssemblyInstruction(hex(0x100000100 + 4 * i), "ldr x0, [x1]"),
                AssemblyInstruction(hex(0x100000104 + 4 * i), "add x1, x1, #8"),
            ],
            unavailable_reason="" if i == 0 else "DWARF unavailable for this site",
            symbolizer="llvm-symbolizer" if i == 0 else "",
            source_status="available" if i == 0 else "unavailable",
        )
        for i in range(10)
    ]
    sites.append(SampledInstruction(
        runtime_address="0x10400012a", object_address="0x10000012a",
        sample_weight=1.25, sample_pct=2.5, symbol="unresolved",
        instruction=None, inline_frames=[], context=[],
        unavailable_reason="PC does not match an instruction boundary",
    ))
    code = SampledCodeReport(
        available=True, unavailable_reason="", artifact_path="/release/bench",
        artifact_sha256="a" * 64, image_uuid="11111111-2222-3333-4444-555555555555",
        architecture="arm64", runtime_load_address="0x104000000",
        total_sample_weight=50, mapped_sample_weight=25,
        sites=sites, warnings=["Some sites have no DWARF inline information"],
        debug_artifact_path="/symbols/bench.dSYM/Contents/Resources/DWARF/bench",
        debug_artifact_sha256="b" * 64, debug_image_uuid="11111111-2222-3333-4444-555555555555",
        source_sample_weight=2.5, inline_sample_weight=2.5,
    )
    return HotspotReport(
        mode="xctrace", total_weight=50, weight_unit="samples", sampled_code=code,
        warnings=["PMU counters cover a separate whole-process run"],
    )


class TestInstructionCLI(unittest.TestCase):
    def invoke(self, arguments, report, backend="discover_hot_instructions_live"):
        out, err = StringIO(), StringIO()
        with patch.object(cli, backend, return_value=report) as acquire, \
             redirect_stdout(out), redirect_stderr(err):
            status = cli.main(["discover", *arguments])
        return status, out.getvalue(), err.getvalue(), acquire

    def test_live_instruction_text_retains_all_pcs_inline_frames_and_context(self):
        report = instruction_report()
        status, text, error, acquire = self.invoke([
            "--instructions", "--seconds", "3", "--warmup-seconds", "0.5",
            "--cwd", "/release", "--top", "2", "--trace-output", "/tmp/kept.trace",
            "--debug-file", "/symbols/bench.dSYM",
            "--", "./bench", "input with spaces", "--iterations", "20",
        ], report)
        self.assertEqual((status, error), (0, ""))
        acquire.assert_called_once_with(
            ["./bench", "input with spaces", "--iterations", "20"],
            cwd="/release", sample_seconds=3, warmup_seconds=0.5,
            top_k=2, trace_output="/tmp/kept.trace", debug_file="/symbols/bench.dSYM",
            call_graph="dwarf",
        )
        self.assertIn("Artifact: /release/bench", text)
        self.assertIn("SHA-256=" + "a" * 64, text)
        self.assertIn("UUID=11111111-2222-3333-4444-555555555555", text)
        self.assertIn("architecture=arm64", text)
        self.assertIn("Runtime load address: 0x104000000", text)
        self.assertIn("25/50 sample weight (50.00%)", text)
        self.assertIn("Debug artifact: /symbols/bench.dSYM/Contents/Resources/DWARF/bench", text)
        self.assertIn("Debug identity: SHA-256=" + "b" * 64, text)
        self.assertIn("Innermost source coverage: 2.5/50 sample weight (5.00%)", text)
        self.assertIn("Supplied multi-frame inline coverage: 2.5/50 sample weight (5.00%)", text)
        self.assertIn("not complete inline ancestry", text)
        self.assertIn("Source: available | symbolizer=llvm-symbolizer", text)
        self.assertIn("Source: unavailable | symbolizer=unavailable", text)
        self.assertIn("not redistributed", text)
        self.assertIn("not causal event counts", text)
        self.assertIn("Weight 2.5 (5.00%)", text)
        for site in report.sampled_code.sites:
            self.assertIn(f"runtime PC={site.runtime_address}", text)
            self.assertIn(f"object PC={site.object_address}", text)
        self.assertEqual(text.count("inline_0 at src/kernel.rs:10:1"), 2)
        self.assertIn("inline_9 at src/kernel.rs:19:10", text)
        self.assertIn("Instruction: ldr x0, [x1]", text)
        self.assertIn("=> 0x100000100: ldr x0, [x1]", text)
        self.assertIn("0x100000104: add x1, x1, #8", text)
        self.assertIn("Instruction: unavailable", text)
        self.assertIn("PC does not match an instruction boundary", text)
        self.assertIn("DWARF inline chain: unavailable", text)
        self.assertIn("DWARF unavailable for this site", text)
        self.assertIn("Some sites have no DWARF inline information", text)
        self.assertIn("PMU counters cover a separate whole-process run", text)
        self.assertEqual(text.count("Sampled release instructions ("), 1)
        self.assertEqual(text.count("| Rank |"), 1)

    def test_outlined_caller_source_does_not_replace_missing_leaf_source(self):
        report = instruction_report()
        site = report.sampled_code.sites[1]
        site.symbol = "OUTLINED_FUNCTION_7"
        site.caller_contexts = [
            CallerContext(
                sample_weight=2, sample_pct=4,
                native_return_address="0x104000204", callsite_address="0x100000200",
                instruction="bl 0x100000104",
                inline_frames=[InlineFrame("decode", "codec.c", 71, 9)],
                symbolizer="llvm-symbolizer", source_status="available", unavailable_reason="",
            ),
            CallerContext(
                sample_weight=.5, sample_pct=1,
                native_return_address="0x104000304", callsite_address="", instruction=None,
                inline_frames=[], symbolizer="", source_status="unavailable",
                unavailable_reason="Return address is not preceded by a call instruction",
            ),
        ]
        report.sampled_code.contextual_sample_weight = 2
        status, text, error, _ = self.invoke(["--instructions", "--", "bench"], report)
        self.assertEqual((status, error), (0, ""))
        self.assertIn("Verified native caller source context: 2/50", text)
        self.assertIn("not sampled instruction heat or recovered leaf source", text)
        self.assertIn("native return=0x104000204 | object call site=0x100000200", text)
        self.assertIn("Call instruction: bl 0x100000104", text)
        self.assertIn("decode at codec.c:71:9", text)
        self.assertIn("Return address is not preceded by a call instruction", text)
        self.assertIn("Source: unavailable | symbolizer=unavailable", text)
        self.assertIn("Innermost source coverage: 2.5/50", text)
        self.assertEqual(site.inline_frames, [])

    def test_trace_json_preserves_every_evidence_field(self):
        report = instruction_report()
        status, text, error, acquire = self.invoke([
            "--instructions", "--trace", "/tmp/input.trace", "--binary", "/release/bench",
            "--warmup-seconds", "0.75", "--seconds", "2", "--top", "1", "--json",
            "--debug-file", "/symbols/bench.dwarf",
        ], report, backend="parse_xctrace_bundle")
        self.assertEqual((status, error), (0, ""))
        self.assertEqual(json.loads(text), asdict(report))
        acquire.assert_called_once_with(
            "/tmp/input.trace", table="auto", top_k=1,
            binary_path="/release/bench", warmup_seconds=0.75, sample_seconds=2,
            debug_file="/symbols/bench.dwarf",
        )

    def test_unavailable_capture_keeps_identity_and_reason_without_fabricated_sites(self):
        report = instruction_report()
        code = report.sampled_code
        code.available = False
        code.unavailable_reason = "Mach-O UUID mismatch"
        code.mapped_sample_weight = 0
        code.sites = []
        status, text, error, _ = self.invoke(["--instructions", "--", "bench"], report)
        self.assertEqual((status, error), (0, ""))
        self.assertIn("UNAVAILABLE: Mach-O UUID mismatch", text)
        self.assertIn("0/50 sample weight (0.00%)", text)
        self.assertIn("Artifact: /release/bench", text)
        self.assertNotIn("runtime PC=", text)
        self.assertNotIn("Instruction: ldr", text)

    def test_zero_sample_capture_has_no_division_or_false_full_coverage(self):
        report = instruction_report()
        code = report.sampled_code
        code.available = False
        code.unavailable_reason = "No raw running samples"
        code.total_sample_weight = code.mapped_sample_weight = 0
        code.sites = []
        status, text, error, _ = self.invoke(["--instructions", "--", "bench"], report)
        self.assertEqual((status, error), (0, ""))
        self.assertIn("0/0 sample weight (unavailable (no samples))", text)
        self.assertIn("UNAVAILABLE: No raw running samples", text)
        self.assertNotIn("100.00%", text)

    def test_default_live_sampling_keeps_its_backend_and_output(self):
        report = HotspotReport(mode="live_sample", total_weight=7, weight_unit="samples")
        status, text, error, acquire = self.invoke([
            "--include-system", "--warmup-seconds", "0.25", "--", "bench", "arg",
        ], report, backend="discover_hotspots_live")
        self.assertEqual((status, error), (0, ""))
        acquire.assert_called_once_with(
            ["bench", "arg"], cwd=None, sample_seconds=1, top_k=10,
            include_system=True, warmup_seconds=0.25, call_graph="dwarf", trace_output=None,
        )
        self.assertIn("mode=live_sample, total=7 samples", text)
        self.assertNotIn("Sampled release instructions", text)

    def test_default_trace_import_does_not_request_instruction_resolution(self):
        report = HotspotReport(mode="xctrace", total_weight=7, weight_unit="samples")
        status, text, error, acquire = self.invoke([
            "--trace", "input.trace", "--json",
        ], report, backend="parse_xctrace_bundle")
        self.assertEqual((status, error), (0, ""))
        acquire.assert_called_once_with("input.trace", table="auto", top_k=10)
        self.assertIsNone(json.loads(text)["sampled_code"])

    def test_invalid_instruction_flags_cannot_start_any_acquisition(self):
        cases = [
            (["--debug-file", "bench.dSYM", "--", "bench"], "--debug-file requires"),
            (["--debug-file", "bench.dSYM", "--trace", "in.trace"], "--debug-file requires"),
            (["--debug-file", "bench.dSYM", "--source-dir", "src"], "--debug-file requires"),
            (["--instructions", "--trace", "input.trace"], "requires --binary"),
            (["--binary", "bench", "--trace", "input.trace"], "--binary requires"),
            (["--instructions", "--binary", "bench", "--", "bench"], "--binary requires"),
            (["--trace-output", "out.trace", "--", "bench"], "--trace-output requires"),
            (["--instructions", "--trace-output", "out.trace"], "--trace-output requires"),
            (["--instructions", "--trace", "in.trace", "--binary", "bench",
              "--trace-output", "out.trace"], "--trace-output requires"),
            (["--instructions", "--source-dir", "src"], "not --source-dir"),
            (["--instructions", "--trace", "in.trace", "--binary", "bench",
              "--", "bench"], "not both"),
            (["--instructions", "--include-system", "--", "bench"], "default live stack sampling"),
            (["--include-system", "--source-dir", "src"], "default live stack sampling"),
            (["--include-system", "--trace", "in.trace"], "default live stack sampling"),
            (["--table", "auto", "--source-dir", "src"], "aggregate --trace"),
            (["--table", "auto", "--", "bench"], "aggregate --trace"),
            (["--instructions", "--table", "auto", "--trace", "in.trace",
              "--binary", "bench"], "aggregate --trace"),
            (["--instructions"], "provide"),
        ]
        for arguments, message in cases:
            with self.subTest(arguments=arguments), ExitStack() as stack:
                acquisitions = [stack.enter_context(patch.object(cli, name)) for name in (
                    "discover_hot_instructions_live", "discover_hotspots_live",
                    "parse_xctrace_bundle", "discover_static_candidates",
                )]
                out, err = StringIO(), StringIO()
                stack.enter_context(redirect_stdout(out))
                stack.enter_context(redirect_stderr(err))
                stack.enter_context(patch.object(cli.sys, "platform", "darwin"))
                self.assertEqual(cli.main(["discover", *arguments]), 2)
                self.assertIn(message, err.getvalue())
                self.assertEqual(out.getvalue(), "")
                for acquire in acquisitions:
                    acquire.assert_not_called()


if __name__ == "__main__":
    unittest.main()
