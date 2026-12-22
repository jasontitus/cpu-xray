"""Tests for CPU profile detection and the Zen 3 profile used by CI runners."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from cpu_xray import cpu_profiles


class Zen3ProfileTests(unittest.TestCase):
    def test_profile_shape_and_aliases(self):
        profile = cpu_profiles.CPU_PROFILES["amd_zen3"]
        self.assertEqual(profile.isa, "x86_64")
        self.assertEqual(profile.llvm_mcpu, "znver3")
        self.assertEqual(profile.simd_width_bits, 256)
        self.assertNotIn("AVX512F", profile.simd_extensions)
        self.assertIn("AVX2", profile.simd_extensions)
        self.assertEqual(cpu_profiles.resolve_cpu_profile("zen3").cpu_id, "amd_zen3")
        self.assertEqual(cpu_profiles.resolve_cpu_profile("milan").cpu_id, "amd_zen3")

    def test_epyc_7763_cpuid_maps_to_zen3(self):
        info = {
            "vendor_id": "AuthenticAMD",
            "cpu family": "25",
            "model": "1",
            "model name": "AMD EPYC 7763 64-Core Processor",
        }
        with mock.patch.object(cpu_profiles, "_linux_cpuinfo", return_value=info), \
                mock.patch.object(cpu_profiles.platform, "system", return_value="Linux"), \
                mock.patch.object(cpu_profiles, "_overlay_host_topology", side_effect=lambda p: p), \
                mock.patch.dict(os.environ, {"CPU_XRAY_CPU_PROFILE": ""}):
            self.assertEqual(cpu_profiles.detect_local_cpu_id(), "amd_zen3")
            self.assertEqual(cpu_profiles.resolve_cpu_profile("local").cpu_id, "amd_zen3")
            self.assertEqual(cpu_profiles.resolve_cpu_profile(None).cpu_id, "amd_zen3")

    def test_genoa_cpuid_maps_to_zen4(self):
        info = {
            "vendor_id": "AuthenticAMD",
            "cpu family": "25",
            "model": "17",
            "model name": "AMD EPYC 9654 96-Core Processor",
        }
        with mock.patch.object(cpu_profiles, "_linux_cpuinfo", return_value=info), \
                mock.patch.object(cpu_profiles.platform, "system", return_value="Linux"), \
                mock.patch.object(cpu_profiles, "_overlay_host_topology", side_effect=lambda p: p):
            self.assertEqual(cpu_profiles.detect_local_cpu_id(), "amd_zen4")

    def test_env_override_resolves_local_and_none(self):
        with mock.patch.dict(os.environ, {"CPU_XRAY_CPU_PROFILE": "amd_zen4"}):
            self.assertEqual(cpu_profiles.resolve_cpu_profile("local").cpu_id, "amd_zen4")
            self.assertEqual(cpu_profiles.resolve_cpu_profile(None).cpu_id, "amd_zen4")
            self.assertEqual(cpu_profiles.resolve_cpu_profile("zen3").cpu_id, "amd_zen3")

    def test_invalid_env_override_fails_closed(self):
        with mock.patch.dict(os.environ, {"CPU_XRAY_CPU_PROFILE": "not-a-cpu"}):
            with self.assertRaisesRegex(ValueError, "CPU_XRAY_CPU_PROFILE"):
                cpu_profiles.resolve_cpu_profile("local")

    def test_unknown_amd_cpuid_still_fails_closed(self):
        info = {
            "vendor_id": "AuthenticAMD",
            "cpu family": "21",
            "model": "2",
            "model name": "AMD FX(tm)-8350 Eight-Core Processor",
        }
        with mock.patch.object(cpu_profiles, "_linux_cpuinfo", return_value=info), \
                mock.patch.object(cpu_profiles.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(ValueError, "Unsupported local CPU"):
                cpu_profiles.detect_local_cpu_id()


if __name__ == "__main__":
    unittest.main()
