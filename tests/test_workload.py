"""Consumer-visible lexical state and diagnostic telemetry validation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cpu_xray.workload import analyze_workload, import_telemetry


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "input.json"

    def analyze(self, content, block_size=64):
        self.path.write_bytes(content)
        return analyze_workload(self.path, block_size=block_size)

    def test_escaped_quotes_and_backslashes_across_every_block_boundary(self):
        # Both even and odd backslash runs, structural-looking string contents,
        # an empty string, and an escaped Unicode spelling are represented.
        values = ['a"b\\', '{}[],:', '', 'back\\\\slash', '\\u1234']
        raw = json.dumps(values, separators=(',', ':')).encode()
        payload_lengths = [len(json.dumps(value).encode()) - 2 for value in values]
        for block_size in (1, 2, 3, 4, 7, 16, 64):
            with self.subTest(block_size=block_size):
                result = self.analyze(raw, block_size)
                self.assertEqual(result['structural_bytes'], 6)
                self.assertEqual(result['structurals'], {'{': 0, '}': 0, '[': 1, ']': 1, ',': 4, ':': 0})
                self.assertEqual(result['strings']['completed'], 5)
                self.assertEqual(result['strings']['escaped_completed'], 3)
                self.assertEqual(result['strings']['escape_sequences'], 5)
                self.assertEqual(result['strings']['completed_payload_bytes'], sum(payload_lengths))
                self.assertEqual(result['strings']['max_completed_length_bytes'], max(payload_lengths))
                self.assertFalse(result['strings']['unterminated'])
                histogram = result['blocks']['structural_popcount_histogram']
                self.assertEqual(sum(int(k) * v for k, v in histogram.items()), 6)
                self.assertEqual(sum(histogram.values()), (len(raw) + block_size - 1) // block_size)

    def test_unicode_split_bytes_and_ascii_tail_denominators(self):
        result = self.analyze('["é😀",0]'.encode('utf-8'), 4)
        self.assertEqual(result['bytes'], 12)
        self.assertEqual(result['non_ascii_bytes'], 6)
        self.assertEqual(result['unicode_code_points'], 8)
        self.assertTrue(result['utf8_valid'])
        self.assertEqual(result['blocks']['ascii_count'], 1)
        self.assertAlmostEqual(result['blocks']['ascii_fraction'], 1 / 3)
        self.assertEqual(result['strings']['completed_payload_bytes'], 6)
        tail = self.analyze(b'{} ', 2)
        self.assertEqual(tail['blocks']['count'], 2)
        self.assertEqual(tail['blocks']['full_count'], 1)
        self.assertEqual(tail['blocks']['tail_bytes'], 1)
        self.assertEqual(tail['blocks']['structural_popcount_histogram'], {'2': 1, '0': 1})
        self.assertEqual(tail['blocks']['ascii_fraction'], 1)
        self.assertEqual(tail['blocks']['ascii_full_fraction'], 1)

    def test_empty_and_short_inputs_are_not_assumed_parser_call_distributions(self):
        result = self.analyze(b'')
        self.assertIsNone(result['blocks']['ascii_fraction'])
        self.assertIsNone(result['strings']['escape_density_per_payload_byte'])
        self.assertEqual(result['blocks']['count'], 0)
        self.assertTrue(result['short_input']['empty'])
        self.assertEqual(result['short_input']['scope'], 'one_file_not_runtime_call_lengths')
        short = self.analyze(b'0')
        self.assertTrue(short['short_input']['less_than_one_block'])
        self.assertIsNone(short['blocks']['ascii_full_fraction'])
        self.assertEqual(short['blocks']['structural_popcount_histogram'], {'0': 1})
        full = self.analyze(b' ' * 64)
        self.assertFalse(full['short_input']['less_than_one_block'])
        self.assertTrue(full['short_input']['at_most_one_block'])

    def test_lexical_scan_does_not_claim_valid_json_or_complete_string(self):
        result = self.analyze(b'{ invalid "a\\', 1)
        self.assertFalse(result['json_validated'])
        self.assertEqual(result['evidence_kind'], 'lexical_bytes_not_parser_runtime')
        self.assertEqual(result['structural_bytes'], 1)
        self.assertEqual(result['strings']['started'], 1)
        self.assertEqual(result['strings']['completed'], 0)
        self.assertTrue(result['strings']['unterminated'])
        self.assertTrue(result['strings']['trailing_escape'])
        self.assertEqual(result['strings']['unfinished_length_bytes'], 2)
        self.assertEqual(result['strings']['length_histogram_bytes'], {})
        self.assertTrue(result['utf8_valid'])

    def test_invalid_and_incomplete_utf8_remain_byte_evidence(self):
        for raw in (b'["\xff"]', b'"\xf0\x9f'):
            with self.subTest(raw=raw):
                result = self.analyze(raw, 1)
                self.assertFalse(result['utf8_valid'])
                self.assertIsNone(result['unicode_code_points'])
                self.assertEqual(result['bytes'], len(raw))
                self.assertEqual(result['provenance']['workload']['sha256'], hashlib.sha256(raw).hexdigest())
                json.dumps(result, allow_nan=False)

    def test_logarithmic_lengths_keep_long_string_statistics_bounded(self):
        result = self.analyze(b'["' + b'x' * 100000 + b'",""]')
        self.assertEqual(result['strings']['length_histogram_bytes'], {'65536-131071': 1, '0': 1})
        self.assertEqual(result['strings']['max_completed_length_bytes'], 100000)
        self.assertEqual(result['structural_bytes'], 3)

    def test_invalid_block_sizes_and_formats_are_rejected(self):
        self.path.write_bytes(b'[]')
        for size in (True, 0, -1, 1.5, 1048577):
            with self.subTest(size=size), self.assertRaises(ValueError):
                analyze_workload(self.path, block_size=size)
        with self.assertRaises(ValueError):
            analyze_workload(self.path, format='csv')


class InstrumentedTelemetryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'telemetry.json'

    def document(self):
        return {'version': 1,
                'provenance': {name: {'path': name, 'sha256': 'a' * 64}
                               for name in ('source', 'workload', 'artifact')},
                'counters': {'allocations': {'value': 2, 'unit': 'calls'},
                             'bytes_copied': {'value': 80, 'unit': 'bytes'}},
                'histograms': {'lz4_match_length': {'unit': 'bytes', 'bins': [
                    {'value': 4, 'count': 3}, {'value': 16, 'count': 1}], 'total_count': 4},
                    'lz4_offset': {'unit': 'bytes', 'bins': [{'value': 1, 'count': 4}]},
                    'lz4_search_depth': {'unit': 'probes', 'bins': [{'value': 0, 'count': 1},
                                                                              {'value': 2, 'count': 3}]}}}

    def load(self, data):
        self.path.write_text(json.dumps(data))
        return import_telemetry(self.path)

    def test_algorithm_agnostic_counts_units_and_provenance_are_preserved(self):
        result = self.load(self.document())
        self.assertEqual(result['counters']['bytes_copied'], {'value': 80, 'unit': 'bytes'})
        self.assertEqual(result['histograms']['lz4_match_length']['total_count'], 4)
        self.assertEqual(result['histograms']['lz4_search_depth']['bins'][0], {'value': 0, 'count': 1})
        self.assertEqual(result['provenance']['workload']['sha256'], 'a' * 64)
        self.assertEqual(result['provenance']['identity_status'], 'producer_asserted')
        self.assertEqual(result['provenance']['import']['sha256'], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertFalse(result['release_correspondence'])
        json.dumps(result, allow_nan=False)

    def test_counter_counts_reject_negative_fractional_boolean_and_nonfinite(self):
        for invalid in (-1, 1.5, True, None, '4', float('nan'), float('inf')):
            with self.subTest(invalid=invalid):
                data = self.document()
                data['counters']['allocations']['value'] = invalid
                with self.assertRaises(ValueError):
                    self.load(data)

    def test_histogram_counts_and_values_are_typed_and_totals_consistent(self):
        mutations = [lambda item: item['bins'][0].update(count=-1),
                     lambda item: item['bins'][0].update(count=0.5),
                     lambda item: item['bins'][0].update(count=True),
                     lambda item: item['bins'][0].update(value=float('inf')),
                     lambda item: item['bins'][0].update(value=-1),
                     lambda item: item['bins'][0].update(value=True),
                     lambda item: item['bins'].append({'value': 4.0, 'count': 2}),
                     lambda item: item.update(total_count=5),
                     lambda item: item.update(unit='')]
        for mutate in mutations:
            data = self.document()
            mutate(data['histograms']['lz4_match_length'])
            with self.assertRaises(ValueError):
                self.load(data)

    def test_missing_provenance_invalid_hash_and_empty_evidence_are_rejected(self):
        for key in ('source', 'workload', 'artifact'):
            data = self.document()
            del data['provenance'][key]
            with self.assertRaises(ValueError):
                self.load(data)
        data = self.document()
        data['provenance']['artifact']['sha256'] = 'not-a-hash'
        with self.assertRaises(ValueError):
            self.load(data)
        data = self.document()
        data['counters'] = data['histograms'] = {}
        with self.assertRaises(ValueError):
            self.load(data)

    def test_duplicate_keys_and_overflowing_json_numbers_are_rejected(self):
        self.path.write_text('{"version":1,"version":1}')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            import_telemetry(self.path)
        self.path.write_text('{"version":1,"extra":1e9999}')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            import_telemetry(self.path)


if __name__ == '__main__':
    unittest.main()
