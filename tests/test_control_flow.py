"""LLVM's real array export schema, execution weighting and diagnostic bounds."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cpu_xray.control_flow import import_control_flow


class ControlFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'kernel.c'
        self.source.write_text('int kernel(int x) { if (x) return 1; return 0; }\n')
        self.artifact = self.root / 'instrumented'
        self.artifact.write_bytes(b'instrumented artifact snapshot')
        self.workload = self.root / 'input'
        self.workload.write_bytes(b'workload')
        self.path = self.root / 'coverage.json'

    def document(self):
        # Actual llvm-cov export array order, including the often-misread
        # false-count slot before file_id, expanded_file_id and branch kind.
        branches = [[1, 24, 1, 25, 90, 10, 0, 0, 4],
                    [1, 35, 1, 36, 0, 1, 0, 0, 4]]
        summary = {'branches': {'count': 4, 'covered': 3, 'notcovered': 1, 'percent': 75},
                   'regions': {'count': 2, 'covered': 2, 'notcovered': 0, 'percent': 100},
                   'functions': {'count': 1, 'covered': 1, 'percent': 100}}
        return {'type': 'llvm.coverage.json.export', 'version': '2.0.1',
                'data': [{'files': [{'filename': str(self.source),
                                     'branches': copy.deepcopy(branches), 'expansions': [],
                                     'segments': [[1, 19, 100, True, True, False],
                                                  [1, 47, 0, False, False, False]],
                                     'summary': copy.deepcopy(summary)}],
                          'functions': [{'name': 'kernel', 'count': 100,
                                         'filenames': [str(self.source)],
                                         'branches': branches,
                                         'regions': [[1, 19, 1, 47, 100, 0, 0, 0],
                                                     [1, 35, 1, 46, 10, 0, 0, 3]]}],
                          'totals': summary}]}

    def load(self, data, source=None):
        self.path.write_text(json.dumps(data))
        return import_control_flow(self.path, source=source or self.source,
                                   artifact=self.artifact, workload=self.workload)

    def test_real_export_branch_slots_kinds_and_weighted_counts(self):
        result = self.load(self.document())
        first = result['branches'][0]
        self.assertEqual(first['coordinates'], [1, 24, 1, 25])
        self.assertEqual(first['true_count'], 90)
        self.assertEqual(first['false_count'], 10)
        self.assertEqual((first['file_id'], first['expanded_file_id'], first['kind']), (0, 0, 4))
        self.assertEqual(first['source'], str(self.source))
        self.assertEqual(first['function'], 'kernel')
        self.assertEqual(first['true_fraction'], 0.9)
        self.assertAlmostEqual(first['observation_share'], 100 / 101)
        self.assertEqual(result['summary']['branch_observations'], 101)
        self.assertAlmostEqual(result['summary']['true_fraction'], 90 / 101)
        self.assertEqual(result['summary']['branch_sites'], 2)
        self.assertEqual(result['regions'][1]['kind'], 3)
        self.assertEqual(result['regions'][1]['count'], 10)
        self.assertFalse(result['release_correspondence'])
        self.assertEqual(result['provenance']['association_status'], 'caller_supplied_not_verified_against_export')
        self.assertEqual(result['provenance']['artifact']['sha256'], hashlib.sha256(self.artifact.read_bytes()).hexdigest())
        self.assertEqual(result['provenance']['workload']['sha256'], hashlib.sha256(b'workload').hexdigest())
        json.dumps(result, allow_nan=False)

    def test_mcdc_versioned_layouts_do_not_invent_branch_counts(self):
        records = [
            ('2.0.1', [1, 24, 1, 36, 0, 5, [True, False]]),
            ('3.0.1', [1, 24, 1, 36, 90, 10, 0, 0, 5, [True, False]]),
            ('3.1.0', [1, 24, 1, 36, 90, 10, 0, 0, 5, [True, False],
                       [{'conditions': [True, None], 'executed': True, 'result': True}]]),
        ]
        for version, record in records:
            for view in ('files', 'functions'):
                with self.subTest(version=version, view=view):
                    data = self.document()
                    data['version'] = version
                    data['data'][0][view][0]['mcdc_records'] = [record]
                    result = self.load(data)
                    self.assertEqual(result['summary']['branch_observations'], 101)
                    self.assertEqual(result['summary']['branch_sites'], 2)
                    for index, invalid in ((0, 0), (4 if version.startswith('2.') else 7, 2),
                                           (6 if version.startswith('2.') else 9, [1, False])):
                        bad = copy.deepcopy(data)
                        bad['data'][0]['functions'][0]['mcdc_records'] = [copy.deepcopy(record)]
                        bad['data'][0]['functions'][0]['mcdc_records'][0][index] = invalid
                        with self.assertRaises(ValueError):
                            self.load(bad)

    def test_mcdc_layout_must_match_export_major_version(self):
        for version, record in (
                ('2.0.1', [1, 24, 1, 36, 90, 10, 0, 0, 5, [True]]),
                ('3.0.1', [1, 24, 1, 36, 0, 5, [True]])):
            data = self.document()
            data['version'] = version
            data['data'][0]['files'][0]['mcdc_records'] = [record]
            with self.assertRaisesRegex(ValueError, "layout"):
                self.load(data)

    def test_macro_expansions_and_function_views_are_not_double_counted(self):
        data = self.document()
        data['version'] = '3.1.0'
        function = data['data'][0]['functions'][0]
        function['filenames'].append(str(self.source))
        function['branches'][0][6:9] = [1, 0, 6]
        expansion = {'filenames': function['filenames'],
                     'source_region': [1, 24, 1, 25, 100, 0, 1, 1],
                     'target_regions': [[1, 24, 1, 25, 100, 1, 0, 0]],
                     'branches': [function['branches'][0]]}
        data['data'][0]['files'][0]['expansions'] = [expansion]
        result = self.load(data)
        self.assertEqual(result['summary']['branch_observations'], 101)
        self.assertEqual(result['branches'][0]['kind'], 6)
        self.assertEqual(result['branches'][0]['file_id'], 1)
        self.assertEqual(result['expansions'][0]['source_region']['expanded_file_id'], 1)
        self.assertEqual(result['expansions'][0]['branches'][0]['true_count'], 90)
        self.assertEqual(result['scopes'][0]['branch_scope'], 'function_records')

    def test_skip_functions_uses_file_counts_without_inventing_regions(self):
        data = self.document()
        del data['data'][0]['functions']
        result = self.load(data)
        self.assertEqual(result['summary']['branch_observations'], 101)
        self.assertEqual(result['regions'], [])
        self.assertEqual(result['scopes'][0]['branch_scope'], 'file_records_excluding_expansions')
        self.assertEqual(result['file_views'][0]['segments'][0]['count'], 100)

    def test_zero_and_saturated_counts_do_not_claim_exact_frequencies(self):
        data = self.document()
        for row in data['data'][0]['functions'][0]['branches']:
            row[4:6] = [0, 0]
        result = self.load(data)
        self.assertIsNone(result['summary']['true_fraction'])
        self.assertIsNone(result['branches'][0]['true_fraction'])
        self.assertIsNone(result['branches'][0]['observation_share'])
        data['data'][0]['functions'][0]['branches'][0][4] = (1 << 63) - 1
        result = self.load(data)
        self.assertTrue(result['summary']['counts_may_be_saturated'])
        self.assertIsNone(result['summary']['true_fraction'])
        self.assertIsNone(result['branches'][0]['true_fraction'])
        self.assertIsNone(result['branches'][1]['observation_share'])

    def test_loop_region_counts_can_exceed_function_entry_count(self):
        data = self.document()
        data['data'][0]['functions'][0]['count'] = 1
        result = self.load(data)
        self.assertEqual(result['functions'][0]['count'], 1)
        self.assertEqual(result['regions'][0]['count'], 100)
        self.assertEqual(result['branches'][0]['count'], 100)

    def test_invalid_counts_rejected_in_function_file_region_and_segment_views(self):
        locations = [('branches', 0, 4), ('branches', 0, 5), ('regions', 0, 4)]
        for invalid in (-1, True, 1.5, float('nan'), float('inf'), 1 << 63):
            for field, row, column in locations:
                with self.subTest(invalid=invalid, field=field, column=column):
                    data = self.document()
                    data['data'][0]['functions'][0][field][row][column] = invalid
                    with self.assertRaises(ValueError):
                        self.load(data)
            for field, column in (('branches', 4), ('segments', 2)):
                with self.subTest(invalid=invalid, file_field=field):
                    data = self.document()
                    data['data'][0]['files'][0][field][0][column] = invalid
                    with self.assertRaises(ValueError):
                        self.load(data)
        data = self.document()
        data['data'][0]['functions'][0]['count'] = -1
        with self.assertRaises(ValueError):
            self.load(data)

    def test_inconsistent_summaries_invalid_coordinates_and_file_ids_rejected(self):
        mutations = [lambda data: data['totals']['branches'].update(covered=5),
                     lambda data: data['totals']['branches'].update(notcovered=2),
                     lambda data: data['totals']['branches'].update(percent=25),
                     lambda data: data['functions'][0]['branches'][0].__setitem__(0, 0),
                     lambda data: data['functions'][0]['branches'][0].__setitem__(2, 0),
                     lambda data: data['functions'][0]['branches'][0].__setitem__(6, 1),
                     lambda data: data['functions'][0]['branches'][0].__setitem__(7, 1),
                     lambda data: data['functions'][0]['branches'][0].pop(),
                     lambda data: data['files'][0]['segments'][0].__setitem__(3, 1)]
        for mutate in mutations:
            data = self.document()
            mutate(data['data'][0])
            with self.assertRaises(ValueError):
                self.load(data)

    def test_missing_function_branch_field_does_not_discard_file_evidence(self):
        data = self.document()
        del data['data'][0]['functions'][0]['branches']
        result = self.load(data)
        self.assertEqual(result['summary']['branch_observations'], 101)
        self.assertEqual(result['scopes'][0]['branch_scope'], 'file_records_excluding_expansions')

    def test_summary_only_wrong_format_and_unsupported_versions_rejected(self):
        data = self.document()
        del data['data'][0]['functions']
        for field in ('branches', 'segments', 'expansions'):
            del data['data'][0]['files'][0][field]
        with self.assertRaisesRegex(ValueError, 'summary-only'):
            self.load(data)
        for key, value in (('type', 'llvm.profdata'), ('version', '99.0.0'), ('data', [])):
            data = self.document()
            data[key] = value
            with self.assertRaises(ValueError):
                self.load(data)

    def test_exact_source_root_resolution_and_unavailable_external_sources(self):
        data = self.document()
        data['data'][0]['files'][0]['filename'] = 'kernel.c'
        data['data'][0]['functions'][0]['filenames'] = ['kernel.c', '/different-build/missing.h']
        result = self.load(data, source=self.root)
        source = result['provenance']['source']
        self.assertEqual(source['files'][0]['sha256'], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(source['unavailable_exported_files'], ['/different-build/missing.h'])
        self.assertEqual(source['status'], 'current_snapshots_not_compile_time_verification')
        self.source.unlink()
        with self.assertRaisesRegex(ValueError, 'No exported source'):
            self.load(data, source=self.root)

    def test_multiple_export_units_keep_distinct_sites_and_weighted_totals(self):
        data = self.document()
        second = copy.deepcopy(data['data'][0])
        second['functions'][0]['branches'] = [[1, 24, 1, 25, 1, 0, 0, 0, 4]]
        data['data'].append(second)
        result = self.load(data)
        self.assertEqual(result['summary']['branch_observations'], 102)
        self.assertAlmostEqual(result['summary']['true_fraction'], 91 / 102)
        self.assertEqual([site['export_id'] for site in result['branches']], [0, 0, 1])


if __name__ == '__main__':
    unittest.main()
