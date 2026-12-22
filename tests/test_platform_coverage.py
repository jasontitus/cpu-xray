"""Linux host identification, topology overlay and AArch64 ELF assembly parsing."""
from __future__ import annotations

import io
import os
from pathlib import Path
import platform
import tempfile
import unittest
from unittest import mock

from cpu_xray import cpu_profiles, install_hints
from cpu_xray.ir_asm_analyzer import (_ASM_BB_COMMENT_RE, _ASM_BB_LABEL_RE, _extract_asm_functions,
                                      _extract_innermost_asm_loop)


ALL_FLAGS = " ".join(sorted(set(cpu_profiles._CPUINFO_FLAGS.values())))


def cpuinfo(vendor, family, model, flags=ALL_FLAGS, brand="Test CPU"):
    return {"vendor_id": vendor, "cpu family": str(family), "model": str(model), "model name": brand, "flags": flags}


class IdentityTests(unittest.TestCase):
    def detect(self, info):
        with mock.patch.object(cpu_profiles.platform, "system", return_value="Linux"), \
                mock.patch.object(cpu_profiles, "_linux_cpuinfo", return_value=info):
            return cpu_profiles.detect_local_cpu_id()

    def test_every_identity(self):
        # Written out independently of the implementation's tables.
        intel = {"intel_haswell": (60, 63, 69, 70), "intel_broadwell": (61, 71, 79, 86),
                 "intel_skylake_client": (78, 94, 142, 158, 165, 166), "intel_skylake_server": (85,),
                 "intel_icelake_client": (125, 126), "intel_icelake_server": (106, 108), "intel_rocketlake": (167,),
                 "intel_tigerlake": (140, 141), "intel_alderlake": (151, 154), "intel_raptorlake": (183, 186, 191),
                 "intel_meteorlake": (170, 172), "intel_arrowlake": (197, 198), "intel_lunarlake": (189,),
                 "intel_sapphirerapids": (143,), "intel_emeraldrapids": (207,), "intel_graniterapids": (173, 174),
                 "intel_gracemont": (190,), "intel_sierraforest": (175,)}
        cases = [("GenuineIntel", 6, model, cpu) for cpu, models in intel.items() for model in models]
        cases += [("AuthenticAMD", family, model, cpu) for family, model, cpu in (
            (23, 1, "amd_zen1"), (23, 8, "amd_zen1"), (23, 24, "amd_zen1"), (23, 49, "amd_zen2"),
            (23, 96, "amd_zen2"), (23, 113, "amd_zen2"), (23, 144, "amd_zen2"), (25, 1, "amd_zen3"),
            (25, 33, "amd_zen3"), (25, 80, "amd_zen3"), (25, 17, "amd_zen4"), (25, 97, "amd_zen4"),
            (25, 116, "amd_zen4"), (25, 160, "amd_zen4"), (26, 2, "amd_zen5"), (26, 36, "amd_zen5"),
            (26, 68, "amd_zen5"), (26, 96, "amd_zen5"))]
        for vendor, family, model, expected in cases:
            with self.subTest(vendor=vendor, family=family, model=model):
                self.assertEqual(self.detect(cpuinfo(vendor, family, model)), expected)
        self.assertEqual(sum(len(models) for models in intel.values()),
                         sum(vendor == "GenuineIntel" for vendor, _, _ in cpu_profiles._LINUX_UARCH_MODELS))

    def test_arm_parts_from_cpuinfo_text(self):
        def text(*cores):
            return "".join(f"processor\t: {i}\nCPU implementer\t: {imp}\nCPU part\t: {part}\n\n"
                           for i, (imp, part) in enumerate(cores))
        for cores, expected in (([("0x41", "0xd08")] * 4, "arm_cortex_a72"), ([("0x41", "0xd0b")] * 4, "arm_cortex_a76"),
                                ([("0x41", "0xd0c")] * 2, "arm_neoverse_n1"), ([("0x41", "0xd40")] * 2, "arm_neoverse_v1"),
                                ([("0x41", "0xd49")] * 2, "arm_neoverse_n2"), ([("0x6d", "0xd49")] * 2, "arm_neoverse_n2"),
                                ([("0x41", "0xd4f")] * 2, "arm_neoverse_v2"),
                                ([("0x41", "0xd0b"), ("0x41", "0xd05")], None), ([("0x41", "0xd85")], None)):
            for machine in ("aarch64", "armv7l"):
                with self.subTest(cores=cores, machine=machine), \
                        mock.patch.object(cpu_profiles.platform, "system", return_value="Linux"), \
                        mock.patch.object(cpu_profiles.platform, "machine", return_value=machine), \
                        mock.patch("builtins.open", side_effect=lambda *a, **k: io.StringIO(text(*cores))):
                    if expected and machine == "aarch64":
                        self.assertEqual(cpu_profiles.detect_local_cpu_id(), expected)
                    else:
                        with self.assertRaisesRegex(ValueError, "Unsupported local CPU"):
                            cpu_profiles.detect_local_cpu_id()

    def test_unlisted_models_fail_closed(self):
        for vendor, family, model in (("GenuineIntel", 6, 0xCC), ("GenuineIntel", 6, 0x9C),
                                      ("AuthenticAMD", 26, 0x50), ("AuthenticAMD", 23, 0x48)):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "Unsupported local CPU"):
                self.detect(cpuinfo(vendor, family, model))

    def test_masked_vector_features_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "avx512f"):
            self.detect(cpuinfo("GenuineIntel", 6, 140, flags="avx2"))
        with self.assertRaisesRegex(ValueError, "avx2"):
            self.detect(cpuinfo("GenuineIntel", 6, 158, flags="sse4_2"))
        with self.assertRaisesRegex(ValueError, "avx512_vbmi2"):
            self.detect(cpuinfo("GenuineIntel", 6, 143, flags="avx2 avx512f bmi2"))

    def test_exact_product_keeps_its_own_profile(self):
        info = cpuinfo("GenuineIntel", 6, 158, brand="Intel(R) Core(TM) i7-8809G CPU @ 3.10GHz")
        self.assertEqual(self.detect(info), "intel_kabylake")

    def test_other_sku_does_not_inherit_product_facts(self):
        info = cpuinfo("AuthenticAMD", 25, 17, brand="AMD EPYC 9654 96-Core Processor")
        with mock.patch.object(cpu_profiles.platform, "system", return_value="Linux"), \
                mock.patch.object(cpu_profiles, "_linux_cpuinfo", return_value=info), \
                mock.patch.object(cpu_profiles, "_overlay_host_topology", side_effect=lambda p: p), \
                mock.patch.dict(os.environ, {"CPU_XRAY_CPU_PROFILE": ""}):
            profile = cpu_profiles.resolve_cpu_profile("local")
        self.assertIn("EPYC 9654", profile.display_name)
        self.assertEqual((profile.specification_fields, profile.sources), ((), ()))
        self.assertNotIn("advertised maximum boost", " ".join(profile.model_notes))

    def test_every_alias_and_identity_names_a_profile(self):
        for table in (cpu_profiles.HOST_ALIASES, cpu_profiles._LINUX_UARCH_MODELS, cpu_profiles._LINUX_ARM_PARTS):
            self.assertLessEqual(set(table.values()), set(cpu_profiles.CPU_PROFILES))
        for cpu_id, profile in cpu_profiles.CPU_PROFILES.items():
            self.assertEqual(cpu_id, profile.cpu_id)


class TopologyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.devices = Path(temporary.name)
        self.root = self.devices / "system" / "cpu"

    def cpu(self, number, siblings, core=0, l2="1280K", l3="12M", khz=4700000, driver="intel_pstate"):
        files = {"topology/physical_package_id": 0, "topology/core_id": core,
                 "topology/thread_siblings_list": siblings, "cpufreq/scaling_driver": driver,
                 "cpufreq/cpuinfo_max_freq": khz, "cache/index0/coherency_line_size": 64}
        for index, level, size in ((2, 2, l2), (3, 3, l3)):
            if size:
                files.update({f"cache/index{index}/level": level, f"cache/index{index}/type": "Unified",
                              f"cache/index{index}/size": size})
        for name, value in files.items():
            path = self.root / f"cpu{number}" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{value}\n")

    def pmu(self, name, cpus):
        (self.devices / name).mkdir()
        (self.devices / name / "cpus").write_text(cpus + "\n")

    def overlay(self, cpu_id):
        return cpu_profiles._overlay_host_topology(cpu_profiles.CPU_PROFILES[cpu_id], self.root)

    def test_hybrid_uses_p_core_caches_and_counts_every_other_core_as_e(self):
        for number in (0, 1):
            self.cpu(number, str(number), l2="4M", khz=3800000)      # E-cores first
        for number, siblings, khz in ((2, "2-3", 5500000), (3, "2-3", 5500000), (4, "4-5", 5800000), (5, "4-5", 5800000)):
            self.cpu(number, siblings, l2="2M", khz=khz)
        self.cpu(6, "6", l2="2M", khz=2500000)                       # low-power core, third PMU
        self.pmu("cpu_core", "2-5")
        self.pmu("cpu_atom", "0-1")
        self.pmu("cpu_lowpower", "6")
        profile = self.overlay("intel_arrowlake")
        self.assertEqual((profile.p_cores, profile.e_cores, profile.l2_kb, profile.peak_ghz), (2, 3, 2048, 5.8))

    def test_hybrid_without_core_types_does_not_claim_a_split(self):
        for number in range(4):
            self.cpu(number, str(number))
        profile = self.overlay("intel_alderlake")
        base = cpu_profiles.CPU_PROFILES["intel_alderlake"]
        self.assertEqual((profile.p_cores, profile.e_cores), (base.p_cores, base.e_cores))
        self.assertNotIn("p_cores", profile.host_measured_fields)

    def test_repeated_core_ids_are_distinct_cores(self):
        for number in range(4):
            self.cpu(number, str(number), core=number % 2)
        self.assertEqual(self.overlay("arm_cortex_a72").p_cores, 4)

    def test_missing_l3_keeps_cache_tiers_ordered_without_claiming_a_measurement(self):
        self.cpu(0, "0", l2="2M", l3=None)
        profile = self.overlay("arm_cortex_a72")
        self.assertEqual((profile.l2_kb, profile.l3_or_slc_mb), (2048, 2.0))
        self.assertNotIn("l3_or_slc_mb", profile.host_measured_fields)

    def test_host_values_replace_specification_claims(self):
        self.cpu(0, "0-1", khz=2800000)
        self.cpu(1, "0-1", khz=2800000)
        profile = self.overlay("intel_tigerlake")
        self.assertEqual((profile.p_cores, profile.peak_ghz), (1, 2.8))
        self.assertFalse(set(profile.specification_fields) & set(profile.host_measured_fields))

    def test_peak_clock_needs_a_boost_reporting_driver(self):
        self.cpu(0, "0", driver="acpi-cpufreq")
        profile = self.overlay("amd_zen2")
        self.assertEqual(profile.peak_ghz, cpu_profiles.CPU_PROFILES["amd_zen2"].peak_ghz)
        self.assertNotIn("peak_ghz", profile.host_measured_fields)

    @unittest.skipUnless(platform.system() == "Linux", "Linux sysfs")
    def test_native_runner_counts_physical_cores(self):
        from cpu_xray.profiler import query_host_status
        performance = cpu_profiles._cpu_list(Path("/sys/devices/cpu_core/cpus"))
        groups = {min(siblings) for cpu in Path("/sys/devices/system/cpu").glob("cpu[0-9]*")
                  if (siblings := cpu_profiles._cpu_list(cpu / "topology" / "thread_siblings_list"))
                  and (not performance or int(cpu.name[3:]) in performance)}
        if not groups:
            self.skipTest("no sysfs topology")
        self.assertEqual(query_host_status()["p_cores"], len(groups))


class SplitVectorTests(unittest.TestCase):
    def test_datapath_width(self):
        for cpu_id, bits in (("intel_gracemont", 128), ("intel_sierraforest", 128), ("amd_zen1", 128),
                             ("amd_zen2", 256), ("intel_alderlake", 256), ("intel_tigerlake", 512)):
            with self.subTest(cpu=cpu_id):
                self.assertEqual(cpu_profiles.CPU_PROFILES[cpu_id].vector_datapath_bits, bits)

    def test_peak_clocks_are_plausible(self):
        for cpu_id, profile in cpu_profiles.CPU_PROFILES.items():
            with self.subTest(cpu=cpu_id):
                self.assertTrue(1.5 <= profile.peak_ghz <= 6.2)
                self.assertLess(profile.l1d_kb, profile.l2_kb)


class ElfAArch64AssemblyTests(unittest.TestCase):
    def test_double_slash_comments_do_not_hide_labels(self):
        asm = """\
f:                                      // @f
\t.cfi_startproc
// %bb.0:
\tmov\tx8, xzr
.LBB0_1:                                // =>This Inner Loop Header: Depth=1
\tldr\tw9, [x0, x8, lsl #2]
\tadd\tx8, x8, #1
\tcmp\tx8, x1
\tb.ne\t.LBB0_1
// %bb.2:
\tret
\t.cfi_endproc
                                        // -- End function
"""
        functions = _extract_asm_functions(asm)
        self.assertEqual(list(functions), ["f"])
        insns, method = _extract_innermost_asm_loop(functions["f"])
        self.assertEqual([line.split()[0] for line in insns], ["ldr", "add", "cmp"])
        self.assertEqual(method, "cfg_cycle")

    def test_block_comments_reach_the_loop_header_patterns(self):
        label = _ASM_BB_LABEL_RE.match(".LBB0_1:                // =>This Inner Loop Header: Depth=1")
        self.assertIn("Loop Header", label.group(2))
        block = _ASM_BB_COMMENT_RE.match("// %bb.2:                //   in Loop: Header=BB0_1 Depth=1")
        self.assertIn("Header=BB0_1", block.group(2))


class InstallHintTests(unittest.TestCase):
    def test_hint_matches_distribution(self):
        for ids, expected in (({"omarchy", "arch"}, "pacman -S perf"), ({"fedora"}, "dnf install perf"),
                              ({"debian"}, "apt install linux-perf"),
                              ({"ubuntu", "debian"}, "apt install linux-tools-$(uname -r)"),
                              ({"alpine"}, "install the perf package"), (set(), "apt install linux-tools-$(uname -r)")):
            with self.subTest(ids=ids), mock.patch.object(install_hints, "_distribution_ids", return_value=ids):
                self.assertEqual(install_hints.install_command("perf"), expected)


if __name__ == "__main__":
    unittest.main()
