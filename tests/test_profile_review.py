"""CPU identity, modeled provenance, and unavailable telemetry regressions."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import mock_open, patch

from cpu_xray import cpu_profiles, profiler


class ProfileIdentityTests(unittest.TestCase):
    def setUp(self):
        # These tests exercise host detection; the CI override must not mask it.
        patcher = patch.dict(os.environ, {"CPU_XRAY_CPU_PROFILE": ""})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_unknown_names_never_inherit_local_hardware(self):
        with patch.object(cpu_profiles, "detect_local_cpu_id", return_value="m2_max"):
            for name in ("m2x_max", "m3", "some-epyc", "nuc.invalid", "", "   "):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    cpu_profiles.resolve_cpu_profile(name)
            self.assertEqual(cpu_profiles.resolve_cpu_profile("local").cpu_id, "m2_max")
        for alias, target in (("nuc8i7hvk", "intel_kabylake"), ("M2", "m2_max"),
                              ("m1-mini", "m1"), ("grace", "neoverse_v2")):
            with self.subTest(alias=alias):
                self.assertEqual(cpu_profiles.resolve_cpu_profile(alias).cpu_id, target)
        with patch.dict("os.environ", {"CPU_XRAY_HOST_CPUS": ""}):
            with self.assertRaises(ValueError):
                cpu_profiles.resolve_cpu_profile("mac-studio.local")
        with patch.dict("os.environ", {"CPU_XRAY_HOST_CPUS": "mac-studio.local=m1_ultra, Custom-Box.local=m1_ultra, bad=nope"}):
            self.assertEqual(cpu_profiles.resolve_cpu_profile("mac-studio.local").cpu_id, "m1_ultra")
            self.assertEqual(cpu_profiles.resolve_cpu_profile("custom-box.local").cpu_id, "m1_ultra")
            with self.assertRaisesRegex(ValueError, "CPU_XRAY_HOST_CPUS"):
                cpu_profiles.resolve_cpu_profile("bad")

    def test_unsupported_hosts_do_not_become_supported_skus(self):
        with patch.object(cpu_profiles.platform, "system", return_value="Darwin"), patch.object(
            cpu_profiles.subprocess, "check_output", return_value="Apple M3 Max\n"
        ), self.assertRaisesRegex(ValueError, "Unsupported local CPU"):
            cpu_profiles.resolve_cpu_profile("local")
        with patch.object(cpu_profiles.platform, "system", return_value="Linux"), patch(
            "builtins.open", mock_open(read_data="model name : AMD EPYC 9654\n")
        ), self.assertRaisesRegex(ValueError, "Unsupported local CPU"):
            cpu_profiles.resolve_cpu_profile("local")

    def test_unlisted_apple_variants_require_host_topology(self):
        for brand in ("Apple M1 Pro", "Apple M2", "Apple M3 Max", "Apple M4 Max"):
            with self.subTest(brand=brand), patch.object(cpu_profiles.platform, "system", return_value="Darwin"), patch.object(
                cpu_profiles.subprocess, "check_output",
                side_effect=[brand, "8", "4", "131072", "196608", "16777216", "128"] + [brand] * 2
                + ["8", "4", "131072", "196608", "16777216", "128"] + ["Apple M4 Pro"],
            ):
                profile = cpu_profiles.resolve_cpu_profile("local")
                self.assertEqual(profile.llvm_mcpu, "apple-" + brand.split()[1].lower())
                self.assertEqual(profile.display_name, brand)
                self.assertEqual((profile.p_cores, profile.l1d_kb, profile.l2_kb), (8, 128, 16384))
                self.assertIn("l2_kb", profile.host_measured_fields)
                self.assertFalse(profile.specification_fields)
                self.assertEqual(cpu_profiles.resolve_cpu_profile(profile.cpu_id), profile)  # as commands pass it on
                if profile.cpu_id not in cpu_profiles.HOST_ALIASES:
                    with self.assertRaisesRegex(ValueError, "Unknown CPU profile"):  # another Mac
                        cpu_profiles.resolve_cpu_profile(profile.cpu_id)

        with patch.object(cpu_profiles.platform, "system", return_value="Darwin"), patch.object(
            cpu_profiles.subprocess, "check_output", return_value="Intel(R) Core(TM) i9-9980HK CPU @ 2.40GHz\n"
        ):
            self.assertEqual(cpu_profiles.resolve_cpu_profile("m2").cpu_id, "m2_max")

    def test_supported_product_detection_is_exact(self):
        with patch.object(cpu_profiles.platform, "system", return_value="Darwin"), patch.object(
            cpu_profiles.subprocess, "check_output", return_value="Apple M5 Max\n"
        ):
            self.assertEqual(cpu_profiles.resolve_cpu_profile("local").llvm_mcpu, "apple-m5")
        with patch.object(cpu_profiles.platform, "system", return_value="Linux"), patch(
            "builtins.open", mock_open(read_data="model name : AMD Ryzen 7 9700X 8-Core Processor\n")
        ):
            self.assertEqual(cpu_profiles.resolve_cpu_profile("local").cpu_id, "amd_zen5")

    def test_distinct_server_products_keep_distinct_topologies(self):
        grace = cpu_profiles.resolve_cpu_profile("grace")
        graviton = cpu_profiles.resolve_cpu_profile("graviton4")
        self.assertEqual((grace.p_cores, grace.l2_kb, grace.l3_or_slc_mb), (72, 1024, 114))
        self.assertEqual((graviton.p_cores, graviton.l2_kb), (96, 2048))
        self.assertNotEqual(grace.cpu_id, graviton.cpu_id)
        self.assertIn("l3_or_slc_mb", graviton.to_dict()["provenance"]["assumed_fields"])

    def test_product_specs_are_not_host_measurements(self):
        m5 = cpu_profiles.resolve_cpu_profile("m5_max")
        self.assertEqual((m5.p_cores, m5.e_cores, m5.llvm_mcpu), (18, 0, "apple-m5"))
        for key, ghz, sku in (("amd_zen4", 5.4, "7700X"), ("amd_zen5", 5.5, "9700X")):
            profile = cpu_profiles.resolve_cpu_profile(key)
            self.assertIn(sku, profile.display_name)
            self.assertEqual(profile.peak_ghz, ghz)
            provenance = profile.to_dict()["provenance"]
            self.assertIn("peak_ghz", provenance["specification_fields"])
            self.assertIn("dram_latency_ns", provenance["assumed_fields"])
            self.assertEqual(provenance["kind"], "static_model_not_host_measurement")
        for key in ("m1", "m2_max"):
            profile = cpu_profiles.resolve_cpu_profile(key)
            self.assertIn("l3_or_slc_mb", profile.to_dict()["provenance"]["assumed_fields"])
            self.assertIn("unverified model assumption", cpu_profiles.render_cpu_idiom_sheet(profile))


class TelemetryAvailabilityTests(unittest.TestCase):
    def assert_workload_lock_released(self, lock_path):
        # Signal delivery to descendants can lag the runner's reap.
        with lock_path.open() as lock:
            deadline = time.monotonic() + 0.5
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        self.fail("counter run left a live background workload")
                    time.sleep(0.01)

    def sample_from(self, raw):
        completed = subprocess.CompletedProcess(["runner"], 0, json.dumps(raw), "")
        with patch.object(profiler, "build_cpu_runner", return_value=Path("runner")), patch.object(
            profiler, "_exec_runner", return_value=completed
        ):
            return profiler.exec_with_counters(["workload"])

    def test_timeout_terminates_descendants_not_only_the_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "workload.lock"
            # The descendant holds a lock until exit; an orphan would retain it.
            script = (
                "import fcntl, os, sys, time\n"
                "if os.fork() == 0:\n"
                "    with open(sys.argv[1], 'w') as f:\n"
                "        fcntl.flock(f, fcntl.LOCK_EX)\n"
                "        f.write('ready'); f.flush()\n"
                "        time.sleep(3)\n"
                "    os._exit(0)\n"
                "time.sleep(3)\n"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                profiler._exec_runner([sys.executable, "-c", script, str(lock_path)], 1.0)
            self.assertEqual(lock_path.read_text(), "ready")
            self.assert_workload_lock_released(lock_path)

    def test_completed_runner_does_not_leave_background_workload(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "workload.lock"
            pid_path = Path(tmp) / "workload.pid"
            script = (
                "import fcntl, os, sys, time\n"
                "reader, writer = os.pipe()\n"
                "pid = os.fork()\n"
                "if pid == 0:\n"
                "    os.close(reader)\n"
                "    with open(sys.argv[1], 'w') as f:\n"
                "        fcntl.flock(f, fcntl.LOCK_EX)\n"
                "        null = os.open(os.devnull, os.O_WRONLY)\n"
                "        os.dup2(null, 1); os.dup2(null, 2)\n"
                "        os.write(writer, b'ready'); os.close(writer)\n"
                "        time.sleep(3)\n"
                "    os._exit(0)\n"
                "os.close(writer)\n"
                "with open(sys.argv[2], 'w') as f: f.write(str(pid))\n"
                "os.read(reader, 5)\n"
            )
            try:
                result = profiler._exec_runner(
                    [sys.executable, "-c", script, str(lock_path), str(pid_path)], 1.0)
                self.assertEqual(result.returncode, 0)
                self.assert_workload_lock_released(lock_path)
            finally:
                if pid_path.exists():
                    try:
                        os.kill(int(pid_path.read_text()), signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_interrupt_terminates_the_isolated_workload_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "workload.lock"
            workload = (
                "import fcntl, os, sys, time\n"
                "with open(sys.argv[1], 'w') as f:\n"
                "    fcntl.flock(f, fcntl.LOCK_EX)\n"
                "    f.write(str(os.getpid())); f.flush()\n"
                "    time.sleep(30)\n"
            )
            driver_code = (
                f"import sys; sys.path.insert(0, {str(profiler.HERE.parent)!r})\n"
                "from cpu_xray.profiler import _exec_runner\n"
                f"_exec_runner([sys.executable, '-c', {workload!r}, {str(lock_path)!r}], 30)\n"
            )
            with subprocess.Popen([sys.executable, "-c", driver_code],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as driver:
                try:
                    deadline = time.monotonic() + 2
                    while not lock_path.exists() or not lock_path.read_text():
                        if time.monotonic() >= deadline:
                            self.fail("workload failed to start")
                        time.sleep(0.01)
                    driver.send_signal(signal.SIGINT)
                    driver.wait(timeout=2)
                    self.assert_workload_lock_released(lock_path)
                finally:
                    if driver.poll() is None:
                        driver.kill()
                    if lock_path.exists() and lock_path.read_text():
                        try:
                            os.killpg(int(lock_path.read_text()), signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    @unittest.skipUnless(sys.platform == "darwin", "Darwin rusage capability contract")
    def test_native_energy_requires_kernel_capability_not_only_v6_success(self):
        compiler = shutil.which("clang") or shutil.which("cc")
        if compiler is None:
            self.skipTest("C compiler unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "energy.c"
            binary = root / "energy"
            source.write_text(
                '#include <libproc.h>\n#include <sys/resource.h>\n#include <sys/sysctl.h>\n'
                '#include <stdlib.h>\n#include <string.h>\n'
                'static int capability;\n'
                'static int fake_sysctl(const char *name, void *out, size_t *size, void *in, size_t n) {\n'
                '    (void)name; (void)size; (void)in; (void)n;\n'
                '    if (capability < 0) return -1;\n'
                '    *(int *)out = capability; return 0;\n}\n'
                'static int fake_rusage(int pid, int flavor, rusage_info_t *out) {\n'
                '    (void)pid;\n'
                '    if (flavor != RUSAGE_INFO_V6) return -1;\n'
                '    struct rusage_info_v6 *r = (struct rusage_info_v6 *)out;\n'
                '    memset(r, 0, sizeof(*r)); r->ri_cycles = 10; r->ri_instructions = 20;\n'
                '    return 0;\n}\n'
                '#define sysctlbyname fake_sysctl\n#define proc_pid_rusage fake_rusage\n'
                '#define main cpu_runner_main\n'
                f'#include "{profiler.RUNNER_SRC}"\n'
                '#undef main\n'
                'int main(int argc, char **argv) {\n'
                '    (void)argc; capability = atoi(argv[1]);\n'
                '    char *child[] = {"/usr/bin/true", NULL};\n'
                '    return cmd_exec(NULL, child, NULL, NULL, NULL);\n}\n',
                encoding="utf-8",
            )
            subprocess.run([compiler, "-O0", str(source), "-o", str(binary)],
                           check=True, capture_output=True, timeout=10)
            for capability in (-1, 0, 1):
                with self.subTest(capability=capability):
                    result = subprocess.run([str(binary), str(capability)], check=True,
                                            capture_output=True, text=True, timeout=2)
                    raw = json.loads(result.stdout)
                    self.assertEqual(raw["energy_valid"], capability == 1)
                    self.assertEqual(raw["energy_nj"], 0 if capability == 1 else None)

    def test_native_wall_only_probe_does_not_report_zero_cycle_latency(self):
        if sys.platform != "darwin":
            probe = profiler.run_memory_hierarchy_probe(256)
            self.assertTrue(probe["ok"])
            for row in probe["ladder"]:
                self.assertGreater(row["ns_per_load"], 0)
                if row["pmu_ok"]:
                    self.assertIsNotNone(row["cycles_per_load"])
                    self.assertGreater(row["cycles_per_load"], 0)
                else:
                    self.assertIsNone(row["cycles_per_load"])
        mocked_out = json.dumps({
            "ok": True,
            "ladder": [{"size_kb": 16, "ns_per_load": 1.75, "pmu_ok": False, "cycles_per_load": None}],
            "mlp_probe": {"size_kb": 256, "serial_ns_per_load": 5.0, "mlp8_effective_ns_per_load": 1.0, "mlp8_speedup": 5.0},
            "stream_read_gbs": 50.0,
        })
        with patch.object(profiler, "build_cpu_runner", return_value=Path("runner")), patch.object(
            profiler.subprocess, "run", return_value=subprocess.CompletedProcess(["runner"], 0, mocked_out, "")
        ):
            wall_only = profiler.run_memory_hierarchy_probe(256)
        self.assertTrue(wall_only["ok"])
        self.assertFalse(wall_only["ladder"][0]["pmu_ok"])
        self.assertIsNone(wall_only["ladder"][0]["cycles_per_load"])

    def test_cpu_xray_host_cpus_precedence_and_fail_closed_validation(self):
        from cpu_xray.cpu_profiles import resolve_cpu_profile
        with patch.dict(os.environ, {"CPU_XRAY_HOST_CPUS": "m1=m1_ultra", "CPU_XRAY_CPU_PROFILE": "m4_pro"}, clear=False):
            # Canonical profile IDs take precedence over CPU_XRAY_HOST_CPUS hostnames
            self.assertEqual(resolve_cpu_profile("m1").cpu_id, "m1")
        with patch.dict(os.environ, {"CPU_XRAY_HOST_CPUS": "mac-studio.local="}, clear=False):
            # Empty RHS fails closed instead of silently falling back to HOST_ALIASES
            with self.assertRaisesRegex(ValueError, "CPU_XRAY_HOST_CPUS"):
                resolve_cpu_profile("mac-studio.local")
        with patch.dict(os.environ, {"CPU_XRAY_HOST_CPUS": "mybox.local=local", "CPU_XRAY_CPU_PROFILE": "m4_pro"}, clear=False):
            self.assertEqual(resolve_cpu_profile("mybox.local").cpu_id, "m4_pro")

    def test_energy_zero_remains_distinct_from_unavailable(self):
        for extra, expected in (({}, None), ({"energy_nj": 0}, None),
                                ({"energy_valid": False, "energy_nj": None}, None),
                                ({"energy_valid": True, "energy_nj": 0}, 0.0),
                                ({"energy_valid": True, "energy_nj": 1250000}, 1.25)):
            with self.subTest(extra=extra):
                sample = self.sample_from(dict(ok=True, exit_code=0, **extra))
                self.assertEqual(sample.energy_mj, expected)
                self.assertEqual(json.loads(json.dumps(sample.to_dict()))["energy_mj"], expected)

    def test_timeout_remains_typed_through_abba(self):
        timeout = subprocess.TimeoutExpired(["runner", "exec"], 0.1)
        with patch.object(profiler, "build_cpu_runner", return_value=Path("runner")), patch.object(
            profiler, "_exec_runner", side_effect=timeout
        ), patch.object(profiler, "query_host_status", return_value={"quiet_for_timing": True}):
            for warmup in (True, False):
                with self.subTest(warmup=warmup):
                    result = profiler.run_abba_comparison(["base"], ["cand"], warmup=warmup, fixed_work=True)
                    self.assertFalse(result.ok)
                    self.assertEqual(result.verdict, "EXEC_TIMEOUT")
                    self.assertTrue(result.samples[0].timed_out)
                    self.assertIsNone(result.samples[0].energy_mj)
                    self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))

    def test_native_build_timeouts_are_unavailable_not_measurements(self):
        with patch.object(profiler, "build_cpu_runner", side_effect=subprocess.TimeoutExpired(["cc"], 30)):
            sample = profiler.exec_with_counters(["base"])
            self.assertTrue(sample.timed_out)
            self.assertFalse(sample.pmu_ok)
            host = profiler.query_host_status()
            self.assertFalse(host["ok"])
            self.assertFalse(host["quiet_for_timing"])
            self.assertEqual(host["error_kind"], "TIMEOUT")
            probe = profiler.run_memory_hierarchy_probe(256)
            self.assertFalse(probe["ok"])
            self.assertEqual(probe["error_kind"], "TIMEOUT")

    def test_host_and_probe_execution_timeouts_are_unavailable(self):
        with patch.object(profiler, "build_cpu_runner", return_value=Path("runner")), patch.object(
            profiler.subprocess, "run", side_effect=subprocess.TimeoutExpired(["runner"], 10)
        ):
            self.assertFalse(profiler.query_host_status()["quiet_for_timing"])
            self.assertFalse(profiler.run_memory_hierarchy_probe(256)["ok"])
            result = profiler.run_abba_comparison(["base"], ["cand"], fixed_work=True)
            self.assertFalse(result.ok)
            self.assertEqual(result.verdict, "HOST_STATUS_UNAVAILABLE")
            self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))

    def test_wall_only_comparison_does_not_claim_hardware_verification(self):
        samples = [profiler.ExecSample(label, 0, ms, 0, 0, 0, None, None, 0)
                   for label, ms in (("baseline", 100), ("candidate", 80),
                                     ("candidate", 80), ("baseline", 100))]
        with patch.object(profiler, "query_host_status", return_value={"quiet_for_timing": True}), patch.object(
            profiler, "exec_with_counters", side_effect=samples
        ):
            result = profiler.run_abba_comparison(["base"], ["cand"], warmup=False, rounds=1, fixed_work=True)
        self.assertTrue(result.ok)
        self.assertEqual(result.wall_speedup, 1.25)
        self.assertEqual(result.verdict, "HARDWARE_EVIDENCE_UNAVAILABLE")
        self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))
