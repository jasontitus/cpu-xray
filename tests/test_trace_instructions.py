"""Raw PCs, not Instruments' tagged frame addresses, own instruction heat."""
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray.sampled_code import NativeCaller, SampledCodeReport, SampledInstruction
from cpu_xray.hotspot import HotspotReport, parse_xctrace_bundle
from cpu_xray.trace_instructions import discover_hot_instructions_live, parse_instruction_tables

UUID = "AD0C3029-8C77-3D77-A4BD-9430E4BE44FD"


def table(columns, rows):
    return '<root><schema>' + ''.join(f'<col><mnemonic>{name}</mnemonic></col>' for name in columns) + '</schema>' + ''.join(rows) + '</root>'


def fixture(events):
    raw_rows, profile_rows = [], []
    for event in events:
        timestamp, pc = event['time'], event['pc']
        thread = '<thread><tid>1</tid><process><pid>42</pid></process></thread>'
        returns = ' '.join(str(value) for value in event.get('returns', []))
        registers = ''.join(f'<register-content>{value}</register-content>' for value in event.get('registers', []))
        raw_rows.append(f'<row><sample-time>{timestamp}</sample-time>{thread}'
                        f'<thread-state>{event.get("state", "Running")}</thread-state>'
                        f'<sentinel/><kperf-bt><text-address>{pc}</text-address>'
                        f'<text-addresses>{returns}</text-addresses>{registers}</kperf-bt>'
                        f'<time-sample-kind>{event.get("kind", 0)}</time-sample-kind></row>')
        if not event.get('unjoined'):
            load = event.get('load', '0x104000000')
            image = (f'<binary name="renamed" UUID="{event.get("caller_uuid", UUID)}" '
                     f'arch="{event.get("caller_arch", "arm64")}" load-addr="{load}"/>')
            caller = (f'<frame name="caller" addr="{hex(event["caller_return"] - 1)}">{image}</frame>'
                      if 'caller_return' in event else '<frame name="caller"/>')
            inline = (f'<frame name="inline_leaf" inlined="true" addr="{hex(pc + 1)}">{image}</frame>'
                      if event.get('inline') else '')
            # Tagged leaf differs from the actual PC by one byte.
            profile_rows.append(f'<row><sample-time>{timestamp}</sample-time>{thread}<tagged-backtrace>'
                                f'<frame name="compute" addr="{hex(pc + 1)}"><binary name="renamed" UUID="{UUID}" '
                                f'arch="arm64" load-addr="{load}" path="/old/artifact"/></frame>'
                                f'{inline}{caller}</tagged-backtrace></row>')
    return (table(['time','thread','thread-state','cp-kernel-callstack','cp-user-callstack','sample-type'], raw_rows),
            table(['time','thread','stack'], profile_rows))


def resolved(binary, weights, **kwargs):
    total = kwargs['total_sample_weight']
    sites = [SampledInstruction(hex(pc), hex(pc - kwargs['runtime_load_address'] + 0x100000000),
                               weight, 100 * weight / total, 'compute', 'nop', [], [], '')
             for pc, weight in weights.items()]
    return SampledCodeReport(available=True, total_sample_weight=total,
                             mapped_sample_weight=sum(weights.values()), sites=sites)


class TestInstructionTrace(unittest.TestCase):
    def parse(self, events, **kwargs):
        raw, profile = fixture(events)
        with patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
             patch('cpu_xray.trace_instructions.resolve_sampled_code', side_effect=resolved), \
             patch('cpu_xray.trace_instructions.demangle_symbols', side_effect=lambda names: dict(zip(names,names))):
            return parse_instruction_tables(raw, profile, '/copy/renamed-artifact', **kwargs)

    def context_args(self, events):
        raw, profile = fixture(events)
        with patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
             patch('cpu_xray.trace_instructions.resolve_sampled_code', side_effect=resolved) as resolve, \
             patch('cpu_xray.trace_instructions.demangle_symbols', side_effect=lambda names: dict(zip(names, names))):
            report = parse_instruction_tables(raw, profile, '/release/bench')
        return report, resolve.call_args

    def test_native_register_caller_join_skips_inline_frames_without_adding_heat(self):
        pc, ret = 0x104000080, 0x104000104
        event = {'time': 0, 'pc': pc, 'returns': [0x104000300, 0],
                 'registers': [ret], 'caller_return': ret, 'inline': True}
        report, args = self.context_args([event, event])
        self.assertEqual(report.total_weight, 1)
        self.assertEqual(args.args[1], {pc: 1})
        self.assertEqual(args.kwargs['caller_context_weights'],
                         {pc: {NativeCaller(ret, UUID, 'arm64', 0x104000000): 1}})

    def test_multiple_raw_callers_of_one_leaf_partition_context_weights(self):
        pc, first, second = 0x104000080, 0x104000104, 0x104000204
        events = [{'time': time, 'pc': pc, 'returns': [ret, 0], 'caller_return': ret}
                  for time, ret in enumerate((first, first, second))]
        report, args = self.context_args(events)
        self.assertEqual(report.sampled_code.sites[0].sample_weight, 3)
        self.assertEqual(args.kwargs['caller_context_weights'][pc], {
            NativeCaller(first, UUID, 'arm64', 0x104000000): 2,
            NativeCaller(second, UUID, 'arm64', 0x104000000): 1,
        })

    def test_missing_invalid_and_unmatched_native_contexts_are_explicit(self):
        pc, ret = 0x104000080, 0x104000104
        for extra in ({}, {'caller_return': ret}, {'returns': ['invalid'], 'caller_return': ret},
                      {'returns': [ret + 4], 'caller_return': ret},
                      {'registers': [ret], 'caller_return': ret, 'caller_arch': 'x86_64'}):
            with self.subTest(extra=extra):
                report, args = self.context_args([{'time': 0, 'pc': pc, **extra}])
                contexts = args.kwargs['caller_context_weights'][pc]
                self.assertEqual(sum(contexts.values()), 1)
                native = next(iter(contexts))
                self.assertIsNone(native.return_address)
                self.assertTrue(native.unavailable_reason)
                self.assertEqual(report.sampled_code.mapped_sample_weight, 1)

    def test_conflicting_native_or_derived_callers_do_not_discard_leaf_heat(self):
        pc, ret = 0x104000080, 0x104000104
        event = {'time': 0, 'pc': pc, 'returns': [ret], 'caller_return': ret}
        for changed in ({'returns': [ret + 4]}, {'caller_return': ret + 4}):
            with self.subTest(changed=changed):
                report, args = self.context_args([event, {**event, **changed}, event])
                self.assertEqual(report.total_weight, 1)
                self.assertEqual(args.args[1], {pc: 1})
                contexts = args.kwargs['caller_context_weights'][pc]
                self.assertTrue(next(iter(contexts)).unavailable_reason)

    def test_foreign_caller_keeps_its_own_identity_for_resolver_rejection(self):
        pc, ret = 0x104000080, 0x180000104
        foreign = '00000000-0000-0000-0000-000000000001'
        _, args = self.context_args([{'time': 0, 'pc': pc, 'returns': [ret],
                                     'caller_return': ret, 'caller_uuid': foreign}])
        native = next(iter(args.kwargs['caller_context_weights'][pc]))
        self.assertEqual(native.image_uuid, foreign)
        self.assertEqual(native.return_address, ret)

    def test_exact_raw_pcs_survive_tagged_frame_bias_and_more_than_eight_sites(self):
        events = [{'time': i * 1000000, 'pc': 0x104000080 + i * 4} for i in range(12)]
        report = self.parse(events)
        assert report.sampled_code is not None
        self.assertEqual([site.runtime_address for site in report.sampled_code.sites], [hex(e['pc']) for e in events])
        self.assertEqual(report.total_weight, 12)
        self.assertEqual(report.hotspots[0].exclusive_pct, 100)

    def test_duplicate_blocked_and_stackshot_rows_do_not_inflate_heat(self):
        event = {'time': 0, 'pc': 0x104000080}
        report = self.parse([event, event, {'time': 1, 'pc': 0x104000084, 'state': 'Blocked'},
                             {'time': 2, 'pc': 0x104000088, 'kind': 3}])
        assert report.sampled_code is not None
        self.assertEqual(report.total_weight, 1)
        self.assertEqual(report.sampled_code.sites[0].sample_weight, 1)

    def test_warmup_and_end_window_exclude_setup_and_late_work(self):
        events = [{'time': i * 1000000000, 'pc': 0x104000080 + i * 4} for i in range(4)]
        report = self.parse(events, warmup_seconds=1, sample_seconds=2)
        assert report.sampled_code is not None
        self.assertEqual(report.total_weight, 2)
        self.assertEqual([s.runtime_address for s in report.sampled_code.sites], ['0x104000084','0x104000088'])

    def test_unjoined_samples_stay_in_denominator(self):
        report = self.parse([{'time': 0, 'pc': 0x104000080}, {'time': 1, 'pc': 0x104000084, 'unjoined': True}])
        assert report.sampled_code is not None
        self.assertEqual(report.total_weight, 2)
        self.assertEqual(report.sampled_code.sites[0].sample_pct, 50)
        self.assertEqual(report.hotspots[0].exclusive_pct, 50)
        self.assertTrue(any('UNJOINED_SAMPLES' in w for w in report.warnings))

    def test_conflicting_duplicate_pcs_are_not_arbitrarily_attributed(self):
        report = self.parse([{'time': 0, 'pc': 0x104000080}, {'time': 0, 'pc': 0x104000084}])
        self.assertEqual(report.total_weight, 1)
        self.assertIsNone(report.sampled_code)
        self.assertTrue(any('UNJOINED_SAMPLES' in w for w in report.warnings))

    def test_multiple_image_loads_fail_closed(self):
        report = self.parse([{'time': 0, 'pc': 0x104000080},
                             {'time': 1, 'pc': 0x105000080, 'load': '0x105000000'}])
        self.assertIsNone(report.sampled_code)
        self.assertIn('IMAGE_LOAD_AMBIGUOUS', report.warnings[0])

    def test_rebuilt_artifact_cannot_borrow_old_trace_identity(self):
        raw, profile = fixture([{'time': 0, 'pc': 0x104000080}])
        with patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=('00000000-0000-0000-0000-000000000000', 0x100000000)):
            report = parse_instruction_tables(raw, profile, '/same/name')
        self.assertIsNone(report.sampled_code)
        self.assertIn('ARTIFACT_IDENTITY_MISMATCH', report.warnings[0])

    def test_missing_raw_schema_does_not_guess_from_symbolized_frames(self):
        _, profile = fixture([{'time': 0, 'pc': 0x104000080}])
        report = parse_instruction_tables('<root/>', profile, '/copy/artifact')
        self.assertIsNone(report.sampled_code)
        self.assertIn('raw time-sample schema', report.warnings[0])

    def test_saved_trace_preserves_explicit_debug_selection_to_resolver(self):
        raw, profile = fixture([{'time': 0, 'pc': 0x104000080}])
        debug = Path('/symbols/bench.dSYM')
        with patch('cpu_xray.trace_instructions._export', side_effect=[raw, profile]), \
             patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
             patch('cpu_xray.trace_instructions.resolve_sampled_code', side_effect=resolved) as resolve, \
             patch('cpu_xray.trace_instructions.demangle_symbols', side_effect=lambda names: dict(zip(names, names))):
            report = parse_xctrace_bundle('/saved.trace', binary_path='/release/bench', debug_file=debug)
        self.assertEqual(report.sampled_code.sites[0].instruction, 'nop')
        resolve.assert_called_once_with(
            '/release/bench', {0x104000080: 1}, runtime_load_address=0x104000000,
            image_uuid=UUID, architecture='arm64', total_sample_weight=1, debug_file=debug,
            caller_context_weights={0x104000080: {
                NativeCaller(unavailable_reason="Physical caller image metadata is incomplete"): 1}},
        )

    def test_malformed_numeric_trace_fields_reject_import_without_partial_heat(self):
        raw, profile = fixture([{'time': 0, 'pc': 0x104000080}, {'time': 1, 'pc': 0x104000084}])
        cases = [
            (raw.replace('<sample-time>1</sample-time>', '<sample-time>bad</sample-time>'), profile),
            (raw, profile.replace('<sample-time>1</sample-time>', '<sample-time>bad</sample-time>')),
            (raw.replace(f'<text-address>{0x104000084}</text-address>', '<text-address>bad</text-address>'), profile),
        ]
        for bad_raw, bad_profile in cases:
            with self.subTest(raw=bad_raw), \
                 patch('cpu_xray.trace_instructions._export', side_effect=[bad_raw, bad_profile]), \
                 patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)):
                report = parse_xctrace_bundle('/saved.trace', binary_path='/release/bench')
            self.assertEqual(report.total_weight, 0)
            self.assertIsNone(report.sampled_code)
            self.assertIn('INSTRUCTION_TRACE_UNAVAILABLE', report.warnings[0])

    def test_debug_selection_cannot_be_silently_ignored_by_stack_import(self):
        with self.assertRaisesRegex(ValueError, 'debug_file requires binary_path'):
            parse_xctrace_bundle('/saved.trace', debug_file='/symbols/bench.dSYM')

    def test_recorder_and_status_failures_preserve_counters_and_recover_trace(self):
        for stage in ("launch", "record_timeout", "status_timeout"):
            with self.subTest(stage=stage):
                counters = SimpleNamespace(exit_code=0, cycles=1234)
                def run(argv, **kwargs):
                    if "record" in argv:
                        if stage == "launch":
                            raise OSError("xctrace unavailable")
                        Path(argv[argv.index("--output") + 1]).mkdir()
                        if stage == "record_timeout":
                            raise subprocess.TimeoutExpired(argv, 33)
                        return SimpleNamespace(returncode=54, stderr="")
                    raise subprocess.TimeoutExpired(argv, 15)
                partial = HotspotReport(mode="xctrace:instructions", total_weight=17, weight_unit="samples")
                with patch("cpu_xray.trace_instructions.platform.system", return_value="Darwin"), \
                     patch("cpu_xray.trace_instructions.exec_with_counters", return_value=counters), \
                     patch("cpu_xray.trace_instructions.subprocess.run", side_effect=run), \
                     patch("cpu_xray.trace_instructions.parse_instruction_trace", return_value=partial) as parse:
                    report = discover_hot_instructions_live(["/tmp/bench"], debug_file="/symbols/bench.dSYM")
                if stage != "launch":
                    self.assertEqual(parse.call_args.kwargs["debug_file"], "/symbols/bench.dSYM")
                self.assertEqual(report.exec_counters.cycles, 1234)
                self.assertEqual(report.total_weight, 0 if stage == "launch" else 17)
                self.assertTrue(any("TRACE_CAPTURE_FAILED" in warning for warning in report.warnings))
