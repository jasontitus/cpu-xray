"""Raw PCs, not Instruments' tagged frame addresses, own instruction heat."""
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cpu_xray.sampled_code import InlineFrame, NativeCaller, SampledCodeReport, SampledInstruction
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
            if event.get('caller_inline'):
                caller = '<frame name="caller_inline" inlined="true"/>' + caller
            inline = (f'<frame name="inline_leaf" inlined="true" addr="{hex(pc + 1)}">{image}</frame>'
                      if event.get('inline') else '')
            # Tagged leaf differs from the actual PC by one byte.
            profile_rows.append(f'<row><sample-time>{timestamp}</sample-time>{thread}<tagged-backtrace>'
                                f'<frame name="{event.get("name", "compute")}" addr="{hex(pc + 1)}"><binary name="renamed" UUID="{UUID}" '
                                f'arch="arm64" load-addr="{load}" path="/old/artifact"/></frame>'
                                f'{inline}{caller}</tagged-backtrace></row>')
            if 'library' in event:
                *names, path = event['library']
                system = ''.join(f'<frame name="{name}" addr="{hex(pc + 1)}"><binary name="{Path(path).name}" UUID="{UUID[::-1]}" '
                                 f'arch="arm64" load-addr="0x180000000" path="{path}"/></frame>' for name in names)
                if 'between' in event:  # `std` code inlined into the artifact, or a frame of an unknown image
                    system += event['between'].replace('IMAGE', f'<binary name="renamed" UUID="{UUID}" arch="arm64" load-addr="{load}"/>')
                profile_rows[-1] = profile_rows[-1].replace('<tagged-backtrace>', '<tagged-backtrace>' + system)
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

    def test_system_library_time_is_charged_to_the_calling_function(self):
        strlen = ('_platform_strlen', '/usr/lib/system/libsystem_platform.dylib')
        events = [{'time': 0, 'pc': 0x180000040, 'library': strlen}, {'time': 1, 'pc': 0x180000044, 'library': strlen},
                  {'time': 2, 'pc': 0x104000080}, {'time': 3, 'pc': 0x104000080, 'name': 'main'},
                  {'time': 4, 'pc': 0x170000000, 'library': ('zip_read', '/opt/lib/libzip.dylib')}]
        report = self.parse(events, attribute_library=True)
        self.assertEqual([(h.symbol, h.binary, h.exclusive_weight) for h in report.hotspots],
                         [('compute', 'renamed', 3), ('main', 'renamed', 1), ('zip_read', 'libzip.dylib', 1)])
        self.assertEqual(report.hotspots[0].inclusive_weight, 4)
        self.assertEqual(report.hotspots[0].inlined_library_helpers, [{'function': '_platform_strlen', 'exclusive_pct': 40.0}])
        # Only instructions of the artifact itself count as its instruction heat.
        self.assertEqual({site.runtime_address: site.sample_weight for site in report.sampled_code.sites}, {'0x104000080': 2})
        self.assertEqual(self.parse(events).hotspots[0].symbol, '_platform_strlen')
        for between, names, owner, helpers in (
                ('<frame name="core::slice::copy_from_slice" inlined="true">IMAGE</frame>', ('_platform_memmove',),
                 'compute', ['_platform_memmove']),
                ('', ('_platform_memmove', 'printf'), 'compute', ['printf']),  # the call that `compute` makes
                ('<frame name="???"/>', ('_platform_memmove',), '_platform_memmove', [])):
            with self.subTest(between=between, names=names):
                hotspot, = self.parse([{'time': 0, 'pc': 0x180000040, 'between': between,
                                        'library': (*names, strlen[1])}], attribute_library=True).hotspots
                self.assertEqual((hotspot.symbol, [h['function'] for h in hotspot.inlined_library_helpers]), (owner, helpers))

    def test_link_register_names_the_caller_of_a_frameless_library_function(self):
        def resolve(binary, weights, **kwargs):
            report = resolved(binary, weights, **kwargs)
            for site in report.sites:
                site.instruction = {0x104000200: 'bl 0x100003f00 ; symbol stub for: _strlen', 0x104000300: 'add x0, x0, #1',
                                    0x104000500: 'blraaz x8', 0x104000600: 'bl 0x100003f00', 0x104000700: 'bl 0x100003f00'
                                    }.get(int(site.runtime_address, 16))
                site.inline_frames = {
                    0x104000600: [InlineFrame('core::str::len', '/rustc/0123abcd/library/core/src/str/mod.rs', 9, 1)],
                    0x104000700: [InlineFrame('core::str::len', '/rustc/0123abcd/library/core/src/str/mod.rs', 9, 1),
                                  InlineFrame('helper', '/src/a.rs', 5, 1), InlineFrame('compute', '/src/a.rs', 8, 1)],
                }.get(int(site.runtime_address, 16), [])
                site.symbol = {0x104000200: 'upcase', 0x104000500: 'lookup'}.get(int(site.runtime_address, 16), 'other')
            return report
        library = ('_platform_strlen', '/usr/lib/system/libsystem_platform.dylib')
        for registers, names in (([0x104000204], ['upcase']), ([0x104000204, 0x180000999, 7], ['upcase']),
                                 ([0x104000304], ['main']),               # no call ends there
                                 ([0x104000204, 0x104000504], ['main']),  # ambiguous
                                 ([0x104000504], ['lookup']),
                                 ([0x104000604], ['main']),    # compiled `core` code, which `main` calls
                                 ([0x104000704], ['helper']),  # inlined into `compute`
                                 ([0x180000042], ['main'])):              # `main` made the call itself
            raw, profile = fixture([{'time': 0, 'pc': 0x180000040, 'library': library, 'name': 'main', 'registers': registers}])
            with self.subTest(registers=registers), \
                 patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
                 patch('cpu_xray.trace_instructions.resolve_sampled_code', side_effect=resolve), \
                 patch('cpu_xray.trace_instructions.demangle_symbols', side_effect=lambda names: dict(zip(names, names))):
                report = parse_instruction_tables(raw, profile, '/release/bench', attribute_library=True)
                self.assertEqual([h.symbol for h in report.hotspots], names)
                self.assertEqual(report.hotspots[0].inlined_library_helpers,
                                 [{'function': '_platform_strlen', 'exclusive_pct': 100.0}])
                if names != ['main']:
                    self.assertEqual(report.hotspots[0].top_caller, 'compute' if names == ['helper'] else 'main')
                self.assertFalse([w for w in report.warnings if w.startswith('LIBRARY_CALLER')])
        raw, profile = fixture([{'time': 0, 'pc': 0x180000040, 'library': library, 'name': 'main', 'registers': [0x104000204]}])
        for reason, noted in ('llvm-objdump is unavailable', True), ('No sampled PCs', False):
            with self.subTest(reason), \
                 patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
                 patch('cpu_xray.trace_instructions.resolve_sampled_code',
                       return_value=SampledCodeReport(unavailable_reason=reason)):
                report = parse_instruction_tables(raw, profile, '/release/bench', attribute_library=True)
                self.assertEqual([h.symbol for h in report.hotspots], ['main'])
                self.assertEqual(any(w.startswith('LIBRARY_CALLER_UNVERIFIED') for w in report.warnings), noted)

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

    def test_dwarf_library_prefix_folds_once_preserving_helpers_and_callers(self):
        first, second, ret = 0x104000080, 0x104000084, 0x104000104
        events = [{'time': i, 'pc': pc, 'returns': [ret], 'caller_return': ret}
                  for i, pc in enumerate((first, first, second))]
        events.append({'time': 3, 'pc': first, 'unjoined': True})
        chains = {
            first: [InlineFrame("sort.binarySearch", "/project/.zig-toolchain/lib/std/sort.zig", 12, 1),
                    InlineFrame("decompose", "/project/tokenizer.zig", 20, 1),
                    InlineFrame("normalize", "/project/tokenizer.zig", 40, 1)],
            second: [InlineFrame("mem.readInt", "/opt/zig-0.15/lib/std/mem.zig", 15, 1),
                     InlineFrame("decompose", "/project/tokenizer.zig", 22, 1)],
        }

        def with_chains(*args, **kwargs):
            report = resolved(*args, **kwargs)
            for site in report.sites:
                site.inline_frames = chains[int(site.runtime_address, 16)]
            return report

        raw, profile = fixture(events)
        with patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
             patch('cpu_xray.trace_instructions.resolve_sampled_code', side_effect=with_chains) as resolve, \
             patch('cpu_xray.trace_instructions.demangle_symbols', side_effect=lambda names: dict(zip(names, names))):
            report = parse_instruction_tables(raw, profile, '/release/bench')
        self.assertEqual(report.total_weight, 4)
        owner = report.hotspots[0]
        self.assertEqual(owner.symbol, "decompose")
        self.assertEqual(owner.exclusive_weight, 3)
        self.assertEqual(owner.inclusive_weight, 3)
        self.assertEqual(owner.exclusive_pct, 75)
        self.assertEqual(owner.source_location, "tokenizer.zig:20")
        self.assertEqual(owner.top_caller, "normalize")
        self.assertEqual(owner.inlined_library_helpers, [
            {"function": "sort.binarySearch", "exclusive_pct": 50},
            {"function": "mem.readInt", "exclusive_pct": 25},
        ])
        self.assertEqual(report.sampled_code.sites[0].inline_frames, chains[first])
        self.assertEqual(report.sampled_code.sites[0].sample_weight, 2)
        self.assertEqual(resolve.call_args.kwargs['caller_context_weights'][first],
                         {NativeCaller(ret, UUID, 'arm64', 0x104000000): 2})

    def test_library_folding_preserves_inline_callers_in_outer_physical_frames(self):
        first, second, ret = 0x104000080, 0x104000084, 0x104000104
        raw, profile = fixture([
            {'time': 0, 'pc': first, 'returns': [ret], 'caller_return': ret, 'caller_inline': True},
            {'time': 1, 'pc': second, 'name': 'caller_inline'},
        ])

        def with_chains(*args, **kwargs):
            report = resolved(*args, **kwargs)
            report.sites[0].inline_frames = [
                InlineFrame("sort.binarySearch", "/project/.zig-toolchain/lib/std/sort.zig", 12, 1),
                InlineFrame("work", "/project/work.zig", 20, 1),
            ]
            return report

        with patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
             patch('cpu_xray.trace_instructions.resolve_sampled_code', side_effect=with_chains) as resolve, \
             patch('cpu_xray.trace_instructions.demangle_symbols', side_effect=lambda names: dict(zip(names, names))):
            report = parse_instruction_tables(raw, profile, '/release/bench')
        entries = {entry.symbol: entry for entry in report.hotspots}
        self.assertEqual(entries["work"].top_caller, "caller_inline")
        self.assertEqual(entries["work"].exclusive_weight, 1)
        self.assertEqual(entries["caller_inline"].inclusive_weight, 2)
        self.assertEqual(entries["caller_inline"].exclusive_weight, 1)
        self.assertEqual(report.total_weight, 2)
        self.assertEqual(resolve.call_args.kwargs['caller_context_weights'][first],
                         {NativeCaller(ret, UUID, 'arm64', 0x104000000): 1})

    def test_library_folding_needs_inline_source_proof_not_symbol_spelling(self):
        library = InlineFrame("std::vector::size", "/usr/include/c++/v1/vector", 10, 1)
        project = InlineFrame("consume", "/project/main.cc", 42, 1)
        cases = [
            ([library, project], True, "consume"),
            ([InlineFrame("core::read", "/rustc/abcdef123/library/core/read.rs", 5, 1), project], True, "consume"),
            ([library], True, "compute"),
            ([library, InlineFrame("std::outer", "/usr/include/c++/v1/vector", 20, 1)], True, "compute"),
            ([library, InlineFrame("missing", "", 0, 0), project], True, "compute"),
            ([InlineFrame("std::vector::size", "/project/local.cc", 10, 1), project], True, "compute"),
            ([library, project], False, "compute"),
        ]
        for chain, available, expected in cases:
            with self.subTest(chain=chain, available=available):
                raw, profile = fixture([{'time': 0, 'pc': 0x104000080}])

                def with_chain(*args, **kwargs):
                    report = resolved(*args, **kwargs)
                    report.available = available
                    report.sites[0].inline_frames = chain
                    return report

                with patch('cpu_xray.trace_instructions.read_artifact_identity', return_value=(UUID, 0x100000000)), \
                     patch('cpu_xray.trace_instructions.resolve_sampled_code', side_effect=with_chain):
                    report = parse_instruction_tables(raw, profile, '/release/bench')
                self.assertEqual(report.hotspots[0].symbol, expected)
                self.assertEqual(report.hotspots[0].exclusive_weight, 1)
                if expected == "consume":
                    self.assertEqual(report.hotspots[0].top_caller, "caller")
                    self.assertEqual(report.hotspots[0].source_location, "main.cc:42")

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
