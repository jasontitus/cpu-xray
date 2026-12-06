"""SIMD diagnostics must survive compiler and CLI presentation boundaries."""
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from cpu_xray import cli, ir_asm_analyzer as analyzer
from cpu_xray.cost_model import _render_static_evidence


class SIMDIntegrationTests(unittest.TestCase):
    def profile(self, cpu, triple, instructions):
        ir = f'target triple = "{triple}"\ndefine i32 @work() {{\n ret i32 1\n}}\n'
        assembly = 'work:\n.cfi_startproc\n' + '\n'.join(instructions) + '\n.cfi_endproc\n'
        with patch.object(analyzer, 'compile_source_to_ir_and_asm', return_value=(ir, assembly, [], 'synthetic')), patch.object(analyzer, 'run_llvm_mca_on_loop', return_value=analyzer.MCALoopSimulation(available=False)):
            return analyzer.analyze_source_function(Path('kernel.rs'), 'work', cpu=cpu)

    def test_scalar_fp_is_not_vectorized_work_in_dossier(self):
        result = self.profile('m2_max', 'aarch64-apple-darwin', ['fadd d0, d0, d1', 'ret'])
        self.assertTrue(result.available, result.unavailable_reason)
        self.assertEqual(result.asm_simd_insns, 0)
        self.assertEqual(result.max_simd_bits, 0)
        self.assertEqual(result.simd_summary['kind_counts']['scalar_fp'], 1)
        rendered = '\n'.join(_render_static_evidence(result))
        self.assertIn('scalar_fp', rendered)
        self.assertIn('not lane utilization', rendered)

    def test_avx512_width_survives_static_analysis(self):
        result = self.profile('amd_zen4', 'x86_64-unknown-linux-gnu', ['vpaddd %zmm1, %zmm2, %zmm0', 'retq'])
        self.assertTrue(result.available, result.unavailable_reason)
        self.assertEqual(result.asm_simd_insns, 1)
        self.assertEqual(result.max_simd_bits, 512)
        self.assertEqual(result.simd_summary['family_counts']['avx512'], 1)
        self.assertEqual(result.loop_max_simd_bits, 0)

    def test_sampled_cli_failure_remains_nonzero(self):
        from cpu_xray import simd_report
        output = io.StringIO()
        with patch.object(simd_report, 'analyze_simd_profile', return_value={'available': False, 'unavailable_reason': 'Artifact identity mismatch'}), contextlib.redirect_stdout(output):
            result = cli.main(['analyze-simd', '--sampled-profile', 'profile.json', '--source', 'kernel.cpp', '--function', 'kernel', '--cpu', 'm2_max'])
        self.assertEqual(result, 2)
        self.assertFalse(json.loads(output.getvalue())['available'])
        self.assertIn('identity', json.loads(output.getvalue())['unavailable_reason'])


if __name__ == '__main__':
    unittest.main()
