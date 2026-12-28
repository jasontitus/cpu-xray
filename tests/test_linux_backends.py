"""Linux backends: perf script parsing, ELF identity, CPU detection, CPU-time evidence, Cachegrind."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import struct
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from cpu_xray import cachegrind, cpu_profiles, dependencies as dep, linux_perf, sampled_code  # noqa: E402
from cpu_xray.profiler import ExecSample, _cpu_time_evidence  # noqa: E402

BINARY = "/opt/app/bench"
PERF_SCRIPT = f"""\
      0/0           0.000000: PERF_RECORD_MMAP -1/0: [0xffffffff81000000(0x1258800) @ 0xffffffff81000000]: x [kernel.kallsyms]_text
   100/100      10.000000: PERF_RECORD_MMAP2 100/100: [0x555500001000(0x2000) @ 0x1000 fe:00 1 2]: r-xp {BINARY}
   100/100      10.000010: PERF_RECORD_MMAP2 100/100: [0x7f0000001000(0x1000) @ 0x1000 fe:00 3 4]: r-xp /usr/lib/x86_64-linux-gnu/libc.so.6
   100/100      10.500000:     500000 cpu-clock:
	    555500001010 hot_inner (/opt/app/bench)
	    555500001010 hot_inner (inlined)
	    555500001200 main (/opt/app/bench)

   100/101      10.600000:     250000 cpu-clock:
	    7f0000001100 memcpy (/usr/lib/x86_64-linux-gnu/libc.so.6)
	    555500001200 main (/opt/app/bench)

   100/100      10.700000:     500000 cpu-clock:  555500001010 hot_inner (/opt/app/bench)
"""


class DoctorPerfTests(unittest.TestCase):
    def test_record_probe_needs_valid_output_and_clean_exit(self):
        from cpu_xray.doctor import _probe_perf_recording

        for content, warnings, expected in (
            (linux_perf.PERF_DATA_MAGIC, ["SHORT_WORKLOAD: true exited"], True),
            (linux_perf.PERF_DATA_MAGIC, ["PERF_RECORD_EXIT: permission denied"], False),
            (b"", [], False),
        ):
            def record(argv, data):
                self.assertEqual(argv, ["true"])
                data.write_bytes(content)
                return {}, warnings
            with patch.object(linux_perf, "record_command", side_effect=record):
                self.assertEqual(_probe_perf_recording(), expected)
        with patch.object(linux_perf, "record_command", side_effect=PermissionError):
            self.assertFalse(_probe_perf_recording())

    def test_installed_perf_may_be_blocked_even_with_a_compiler(self):
        from cpu_xray import doctor

        with patch.object(platform, "system", return_value="Linux"), \
                patch.object(linux_perf, "find_perf", return_value="/usr/bin/perf"), \
                patch.object(doctor, "_probe_runner", return_value={"ok": True}), \
                patch.object(doctor, "_valgrind_tools", return_value={"cachegrind": True, "dhat": True}):
            for works, label in ((False, "Cachegrind fallback"), (True, "time sampling with perf")):
                with patch.object(doctor, "_probe_perf_recording", return_value=works):
                    report = doctor.diagnose()
                    self.assertEqual(report["tools"]["perf_record"], works)
                    self.assertIn(label, report["capabilities"]["hotspot_discovery"])


class PerfScriptParsingTests(unittest.TestCase):
    def test_samples_frames_and_mappings(self):
        samples, mappings = linux_perf.parse_perf_script(PERF_SCRIPT)
        self.assertEqual(len(samples), 3)
        first = samples[0]
        self.assertEqual((first.pid, first.tid, first.period, first.event), (100, 100, 500000, "cpu-clock"))
        self.assertEqual(first.time_ns, 10_500_000_000)
        # perf's `(inlined)` pseudo-frames repeat the physical PC and are dropped.
        self.assertEqual([f.ip for f in first.frames], [0x555500001010, 0x555500001200])
        self.assertEqual(first.frames[0].dso, BINARY)
        self.assertEqual(samples[1].tid, 101)
        # A leaf frame on the header line (no call graph) is still captured.
        self.assertEqual([f.symbol for f in samples[2].frames], ["hot_inner"])
        self.assertEqual(len(mappings), 3)
        kernel, image, libc = mappings
        self.assertEqual((kernel.pid, kernel.path), (-1, "[kernel.kallsyms]_text"))
        self.assertEqual((image.pid, image.start, image.length, image.pgoff), (100, 0x555500001000, 0x2000, 0x1000))
        self.assertTrue(image.executable)
        self.assertEqual(image.time_ns, 10_000_000_000)
        self.assertEqual(libc.path, "/usr/lib/x86_64-linux-gnu/libc.so.6")

    def test_frame_parsing_handles_unknown_symbols(self):
        frame = linux_perf._parse_frame("\t    7f00 [unknown] ([unknown])")
        self.assertEqual((frame.ip, frame.symbol, frame.dso), (0x7F00, "[unknown]", "[unknown]"))
        frame = linux_perf._parse_frame("  1234 operator() (anon) (/bin/x)")
        self.assertEqual((frame.symbol, frame.dso), ("operator() (anon)", "/bin/x"))
        self.assertIsNone(linux_perf._parse_frame("not a frame"))

    def test_mapping_selection_and_load_slide(self):
        _, mappings = linux_perf.parse_perf_script(PERF_SCRIPT)
        mapping = linux_perf._mapping_for(mappings, 100, 0x555500001010)
        self.assertEqual(mapping.path, BINARY)
        self.assertIsNone(linux_perf._mapping_for(mappings, 999, 0x555500001010))
        # PT_LOAD: vaddr 0x401000..0x403000 at file offset 0x1000.
        metadata = SimpleNamespace(segments=[(0x400000, 0x401000, 0x0), (0x401000, 0x403000, 0x1000)])
        self.assertEqual(linux_perf._object_address(mapping, metadata, 0x555500001010), 0x401010)
        self.assertEqual(linux_perf._load_slide(mapping, metadata), 0x555500001000 - 0x401000)
        outside = SimpleNamespace(segments=[(0x400000, 0x400100, 0x0)])
        self.assertIsNone(linux_perf._object_address(mapping, outside, 0x555500001010))

    def test_later_mapping_wins_after_exec(self):
        old = linux_perf.PerfMapping(1, 0x1000, 0x1000, 0, "/old", True, 1)
        new = linux_perf.PerfMapping(1, 0x1000, 0x1000, 0, "/new", True, 2)
        self.assertEqual(linux_perf._mapping_for([new, old], 1, 0x1800).path, "/new")

    def test_perf_data_magic(self):
        with tempfile.TemporaryDirectory() as d:
            data, other = Path(d) / "perf.data", Path(d) / "x.trace"
            data.write_bytes(b"PERFILE2" + b"\0" * 8)
            other.write_bytes(b"not perf")
            self.assertTrue(linux_perf.is_perf_data(data))
            self.assertFalse(linux_perf.is_perf_data(other))
            self.assertFalse(linux_perf.is_perf_data(Path(d) / "missing"))


class PerfReviewRegressionTests(unittest.TestCase):
    def test_lone_inlined_row_is_the_physical_frame(self):
        text = (f"   7/7      1.000000:     100 cpu-clock: \n"
                f"\t    1010 work (inlined)\n\t    1010 work.constprop.0 (inlined)\n\t    1200 main ({BINARY})\n")
        samples, _ = linux_perf.parse_perf_script(text)
        self.assertEqual([f.ip for f in samples[0].frames], [0x1010, 0x1200])
        self.assertEqual(samples[0].frames[0].symbol, "work")

    def test_system_dsos_hidden_by_file_name(self):
        for name in ("libc.so.6", "ld-linux-x86-64.so.2", "libstdc++.so.6", "/usr/lib/libm.so.6", "[kernel.kallsyms]"):
            self.assertTrue(linux_perf._SYSTEM_DSO_RE.match(name), name)
        self.assertFalse(linux_perf._SYSTEM_DSO_RE.match("zstd"))

    def test_lld_unaligned_text_segment_slide(self):
        # lld: R at offset 0 (vaddr 0), R+X at unaligned offset 0x5c0 (vaddr 0x15c0); kernel maps R+X with pgoff 0.
        metadata = SimpleNamespace(segments=[(0x0, 0x5c0, 0x0), (0x15c0, 0x3000, 0x5c0)],
                                   executable_ranges=[(0x15c0, 0x3000)])
        mapping = linux_perf.PerfMapping(1, 0x555500001000, 0x2000, 0x0, "/x", True, 0)
        slide = linux_perf._load_slide(mapping, metadata)
        self.assertEqual(slide, 0x555500000000)
        self.assertEqual(linux_perf._object_address(mapping, metadata, 0x555500001727), 0x1727)
        self.assertEqual(0x1727 + slide, 0x555500001727)

    def test_gnu_ld_slide_unchanged(self):
        metadata = SimpleNamespace(segments=[(0x0, 0x800, 0x0), (0x1000, 0x2000, 0x1000)], executable_ranges=[(0x1000, 0x2000)])
        mapping = linux_perf.PerfMapping(1, 0x7000, 0x1000, 0x1000, "/x", True, 0)
        self.assertEqual(linux_perf._load_slide(mapping, metadata), 0x6000)

    def test_mapping_lookup_respects_sample_time(self):
        old = linux_perf.PerfMapping(1, 0x1000, 0x1000, 0, "/old", True, 10)
        new = linux_perf.PerfMapping(1, 0x1000, 0x1000, 0, "/new", True, 20)
        self.assertEqual(linux_perf._mapping_for([old, new], 1, 0x1800, time_ns=15).path, "/old")
        self.assertEqual(linux_perf._mapping_for([old, new], 1, 0x1800, time_ns=25).path, "/new")
        self.assertIsNone(linux_perf._mapping_for([old, new], 1, 0x1800, time_ns=5))
        index = linux_perf._MappingIndex([old, new])
        self.assertEqual(index.find(1, 0x1800, 15).path, "/old")
        self.assertEqual(index.find(1, 0x1800, 25).path, "/new")

    def test_hotspots_weight_samples_by_period(self):
        samples, mappings = linux_perf.parse_perf_script(
            "   1/1      1.000000:     900 cpu-clock:  1000 heavy ([unknown])\n\n"
            "   2/2      1.100000:     100 cpu-clock:  2000 light ([unknown])\n")
        with patch.object(linux_perf, "demangle_symbols", side_effect=lambda names: {n: n for n in names}):
            entries, total, _ = linux_perf.hotspots_from_samples(samples, mappings, include_system=True)
        self.assertEqual(total, 1000.0)
        self.assertEqual({e.symbol: e.exclusive_pct for e in entries}, {"heavy": 90.0, "light": 10.0})

    @unittest.skipUnless(shutil.which("cc") and platform.machine() in ("x86_64", "AMD64"), "x86-64 C compiler required")
    def test_rebuilt_artifact_fails_recorded_build_id_check(self):
        with tempfile.TemporaryDirectory() as d:
            source, binary = Path(d) / "k.c", Path(d) / "k"
            source.write_text("int main(void){return 0;}\n")
            subprocess.run(["cc", "-Wl,--build-id=sha1", str(source), "-o", str(binary)], check=True)
            with binary.open("rb") as stream:
                identity = sampled_code._read_image(stream, "x86_64").image_uuid
            mapping = linux_perf.PerfMapping(5, 0x555500001000, 0x1000, 0x1000, str(binary), True, 0)
            sample = linux_perf.PerfSample(5, 5, 1, 1, "cpu-clock", [linux_perf.PerfFrame(0x555500001000, "main", str(binary))])
            stale = linux_perf.instructions_from_samples([sample], [mapping], binary, recorded_ids={str(binary): "AB" * 20})
            self.assertIn("ARTIFACT_IDENTITY_MISMATCH", stale.warnings[0])
            unknown = linux_perf.instructions_from_samples([sample], [mapping], binary, recorded_ids=None)
            self.assertIn("ARTIFACT_IDENTITY_UNVERIFIED", unknown.warnings[0])
            forked = linux_perf.PerfSample(6, 6, 2, 1, "cpu-clock", [linux_perf.PerfFrame(0x555500001004, "main", str(binary))])
            both = linux_perf.instructions_from_samples([sample, forked], [mapping], binary,
                                                        recorded_ids={str(binary): identity})
            self.assertIn("TARGET_PROCESS_AMBIGUOUS", both.warnings[0])

    def test_call_graph_mode_ignores_workload_argv(self):
        header = "# cmdline : /usr/bin/perf record -o x.data -F 999 -- /opt/dwarf-tools/bench -g\n"
        with patch.object(linux_perf, "find_perf", return_value="/usr/bin/perf"), \
             patch.object(linux_perf.subprocess, "run", return_value=SimpleNamespace(stdout=header, returncode=0)):
            self.assertEqual(linux_perf.recorded_call_graph(Path("x.data")), "none")
        header = "# cmdline : /usr/bin/perf record -o x.data --call-graph dwarf,16384 -- ./bench\n"
        with patch.object(linux_perf, "find_perf", return_value="/usr/bin/perf"), \
             patch.object(linux_perf.subprocess, "run", return_value=SimpleNamespace(stdout=header, returncode=0)):
            self.assertEqual(linux_perf.recorded_call_graph(Path("x.data")), "dwarf")


class ImageIdentityTests(unittest.TestCase):
    def test_normalize_image_id(self):
        self.assertEqual(sampled_code.normalize_image_id("0123456789abcdef0123456789abcdef"),
                         "01234567-89AB-CDEF-0123-456789ABCDEF")
        self.assertEqual(sampled_code.normalize_image_id("01234567-89ab-cdef-0123-456789abcdef"),
                         "01234567-89AB-CDEF-0123-456789ABCDEF")
        build_id = "abf1f6b3" * 5  # GNU build-id (SHA-1, 20 bytes)
        self.assertEqual(sampled_code.normalize_image_id(build_id), build_id.upper())
        for invalid in ("", "xyz", "abc"):
            with self.assertRaises(ValueError):
                sampled_code.normalize_image_id(invalid)

    @unittest.skipUnless(shutil.which("cc") and platform.machine() in ("x86_64", "AMD64"), "x86-64 C compiler required")
    def test_elf_reader_reads_build_id_segments_and_functions(self):
        with tempfile.TemporaryDirectory() as d:
            source, binary = Path(d) / "k.c", Path(d) / "k"
            source.write_text("int hot(int x){return x*3+1;}\nint main(void){return hot(2)-7;}\n")
            subprocess.run(["cc", "-O1", "-Wl,--build-id=sha1", str(source), "-o", str(binary)], check=True)
            note = subprocess.run(["readelf", "-n", str(binary)], capture_output=True, text=True).stdout \
                if shutil.which("readelf") else ""
            with binary.open("rb") as stream:
                image = sampled_code._read_image(stream, "x86_64")
            self.assertEqual(image.format, "elf")
            self.assertEqual(len(image.image_uuid), 40)
            if "Build ID:" in note:
                self.assertEqual(image.image_uuid, note.split("Build ID:")[1].split()[0].upper())
            self.assertTrue(image.segments)
            self.assertTrue(all(end > start for start, end, _ in image.segments))
            self.assertTrue(image.function_starts)
            identity, _ = sampled_code.read_artifact_identity(binary, "x86_64")
            self.assertEqual(identity, image.image_uuid)

    @unittest.skipUnless(shutil.which("cc") and platform.machine() in ("x86_64", "AMD64"), "x86-64 C compiler required")
    def test_elf_without_build_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            source, binary = Path(d) / "k.c", Path(d) / "k"
            source.write_text("int main(void){return 0;}\n")
            subprocess.run(["cc", "-Wl,--build-id=none", str(source), "-o", str(binary)], check=True)
            with binary.open("rb") as stream, self.assertRaisesRegex(ValueError, "build-id"):
                sampled_code._read_image(stream, "x86_64")


class CPUDetectionTests(unittest.TestCase):
    def detect(self, vendor, family, model, brand):
        info = {"vendor_id": vendor, "cpu family": str(family), "model": str(model), "model name": brand}
        with patch.object(cpu_profiles.platform, "system", return_value="Linux"), \
             patch.object(cpu_profiles, "_linux_cpuinfo", return_value=info):
            return cpu_profiles.detect_local_cpu_id()

    def test_family_model_selects_microarchitecture(self):
        self.assertEqual(self.detect("GenuineIntel", 6, 207, "INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz"),
                         "intel_emeraldrapids")
        self.assertEqual(self.detect("GenuineIntel", 6, 143, "Intel(R) Xeon(R) Platinum 8488C"), "intel_sapphirerapids")

    def test_unknown_cpu_still_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Unsupported local CPU"):
            self.detect("AuthenticAMD", 21, 2, "AMD FX(tm)-8350 Eight-Core Processor")

    def test_sysfs_topology_overlay_is_labelled(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for cpu, core in ((0, 0), (1, 0), (2, 1), (3, 1)):
                topology = root / f"cpu{cpu}" / "topology"
                topology.mkdir(parents=True)
                (topology / "physical_package_id").write_text("0\n")
                (topology / "core_id").write_text(f"{core}\n")
            caches = [(0, 1, "Data", "48K"), (1, 1, "Instruction", "32K"), (2, 2, "Unified", "2048K"), (3, 3, "Unified", "105M")]
            for index, level, kind, size in caches:
                cache = root / "cpu0" / "cache" / f"index{index}"
                cache.mkdir(parents=True)
                (cache / "level").write_text(f"{level}\n")
                (cache / "type").write_text(f"{kind}\n")
                (cache / "size").write_text(f"{size}\n")
                (cache / "coherency_line_size").write_text("64\n")
            profile = cpu_profiles._overlay_host_topology(cpu_profiles.CPU_PROFILES["intel_emeraldrapids"], root)
        self.assertEqual((profile.p_cores, profile.e_cores), (2, 0))
        self.assertEqual((profile.l1d_kb, profile.l1i_kb, profile.l2_kb), (48, 32, 2048))
        self.assertAlmostEqual(profile.l3_or_slc_mb, 105.0)
        provenance = profile.to_dict()["provenance"]
        self.assertEqual(provenance["kind"], "static_model_with_host_topology")
        self.assertIn("p_cores", provenance["host_measured_fields"])
        self.assertNotIn("p_cores", provenance.get("assumed_fields", []))


def _sample(task_ms):
    return ExecSample("x", 0, task_ms, 0, 0, 0.0, None, None, 1.0, task_clock_ms=task_ms)


class CPUTimeEvidenceTests(unittest.TestCase):
    def test_faster_with_interval(self):
        base = [_sample(v) for v in (100, 101, 99, 100, 102, 100, 101, 99, 100, 100)]
        cand = [_sample(v) for v in (80, 81, 79, 80, 80, 82, 80, 79, 81, 80)]
        result = _cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.03)
        self.assertEqual(result["verdict"], "CPU_TIME_FASTER")
        self.assertTrue(result["advisory_only"])
        self.assertGreater(result["speedup_95pct_interval"]["lower"], 1.2)

    def test_noise_parity_regression_and_fixed_work(self):
        steady = [_sample(100.0)] * 4
        self.assertEqual(_cpu_time_evidence(steady, steady, fixed_work=True, min_meaningful_speedup=1.03)["verdict"],
                         "CPU_TIME_NEAR_PARITY")
        slower = [_sample(120.0)] * 4
        self.assertEqual(_cpu_time_evidence(steady, slower, fixed_work=True, min_meaningful_speedup=1.03)["verdict"],
                         "CPU_TIME_REGRESSION")
        noisy = [_sample(v) for v in (50, 150, 60, 140)]
        self.assertEqual(_cpu_time_evidence(noisy, steady, fixed_work=True, min_meaningful_speedup=1.03)["verdict"],
                         "CPU_TIME_NOISY")
        self.assertEqual(_cpu_time_evidence(steady, steady, fixed_work=False, min_meaningful_speedup=1.03)["verdict"],
                         "FIXED_WORK_UNCONFIRMED")

    def test_missing_task_clock_is_unavailable(self):
        missing = [ExecSample("x", 0, 1.0, 0, 0, 0.0, None, None, 1.0)]
        self.assertFalse(_cpu_time_evidence(missing, missing, fixed_work=True, min_meaningful_speedup=1.03)["available"])


class X86SemanticsTests(unittest.TestCase):
    def cycle(self, instructions):
        address, encodings = 0x1000, []
        for raw in instructions:
            data = bytes.fromhex(raw)
            encodings.append((address, data))
            address += len(data)
        encodings.append((address, b"\xeb" + struct.pack("b", 0x1000 - address - 2)))
        records, _ = dep._decode_cycle(encodings, "x86_64")
        edges, _ = dep._dependencies(records)
        return records, edges

    def setUp(self):
        try:
            import capstone  # noqa: F401
        except ImportError:
            self.skipTest("capstone required")

    def test_cmov_reads_its_destination(self):
        # add rax, rdx; cmove rax, rcx; mov rbx, rax
        records, edges = self.cycle(["4801d0", "480f44c1", "4889c3"])
        self.assertIn("rax", [read["register"] for read in records[1]["reads"]])
        self.assertTrue(any("CMOVcc" in item["reference"] for item in records[1]["access_adjustments"]))
        self.assertTrue(any(e["producer_address"] == "0x1000" and e["consumer_address"] == "0x1003"
                            and e["register"] == "rax" for e in edges))

    def test_variable_shift_flags_are_not_definite(self):
        records, _ = self.cycle(["48d3e0"])  # shl rax, cl
        flags = [w for w in records[0]["writes"] if w["register"].startswith("flags.")]
        self.assertTrue(flags and not any(w["defined"] for w in flags))
        self.assertTrue(records[0]["unproven_effects"])


CACHEGRIND_OUT = """\
desc: I1 cache:         32768 B, 64 B, 8-way associative
desc: D1 cache:         49152 B, 64 B, 12-way associative
cmd: ./bench
events: Ir I1mr ILmr Dr D1mr DLmr Dw D1mw DLmw Bc Bcm Bi Bim
fl=/src/hot.c
fn=hot
10 100 0 0 50 25 0 0 0 0 20 5 0 0
11 300 0 0 0 0 0 10 1 0 0 0 0 0
fn=cold
40 10 0 0 0 0 0 0 0 0 0 0 0 0
summary: 410 0 0 50 25 0 10 1 0 20 5 0 0
"""


class CachegrindTests(unittest.TestCase):
    def test_parse_totals_functions_and_lines(self):
        events, totals, functions, lines, descriptions = cachegrind.parse_cachegrind_output(CACHEGRIND_OUT)
        self.assertEqual(events[0], "Ir")
        self.assertEqual(totals["Ir"], 410)
        self.assertEqual(functions[("hot", "/src/hot.c")]["Ir"], 400)
        self.assertEqual(functions[("hot", "/src/hot.c")]["Bcm"], 5)
        self.assertEqual(lines[("hot", "/src/hot.c", 10)]["D1mr"], 25)
        self.assertEqual(len(descriptions), 2)
        derived = cachegrind.derive(functions[("hot", "/src/hot.c")])
        self.assertAlmostEqual(derived["branch_mispredict_rate"], 0.25)
        self.assertAlmostEqual(derived["d1_miss_rate"], 26 / 60)
        self.assertIsNone(derived["indirect_mispredict_rate"])

    def test_missing_valgrind_is_unavailable(self):
        with patch.object(cachegrind, "find_valgrind", return_value=None):
            report = cachegrind.simulate_command(["true"])
        self.assertFalse(report.available)
        self.assertIn("valgrind", report.unavailable_reason)

    def test_comparison_matches_functions_across_build_trees(self):
        def report(root, ir):
            row = cachegrind.SimulationRow("hot", f"{root}/lib/compress/hot.c", None, {"Ir": ir, "Bcm": 1, "D1mr": 0})
            return cachegrind.SimulationReport(True, ["x"], totals={"Ir": ir}, functions=[row])
        comparison = cachegrind.compare_simulations(report("/src/base", 100), report("/src/cand", 90))
        self.assertEqual(len(comparison["function_deltas"]), 1)
        delta = comparison["function_deltas"][0]
        self.assertEqual((delta["file"], delta["ir_delta"], delta["complete"]), ("compress/hot.c", -10, True))

    @unittest.skipUnless(shutil.which("valgrind"), "valgrind required")
    def test_live_simulation_and_comparison(self):
        base = cachegrind.simulate_command([shutil.which("true") or "/usr/bin/true"], top_k=3)
        self.assertTrue(base.available, base.unavailable_reason)
        self.assertGreater(base.totals["Ir"], 0)
        comparison = cachegrind.compare_simulations(base, base)
        self.assertAlmostEqual(comparison["ratios_cand_over_base"]["Ir"], 1.0, places=2)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux runner fields")
class LinuxRunnerTests(unittest.TestCase):
    def test_exec_reports_cpu_time_and_counter_source(self):
        from cpu_xray.profiler import exec_with_counters
        try:
            sample = exec_with_counters([sys.executable, "-c", "sum(range(2_000_000))"], label="t", timeout_s=60)
        except RuntimeError as error:
            self.skipTest(f"native runner unavailable: {error}")
        self.assertEqual(sample.exit_code, 0, sample.error)
        self.assertIn(sample.counter_source, ("perf_event_hardware", "perf_event_task_clock", "none"))
        if sample.counter_source != "none":
            self.assertGreater(sample.task_clock_ms, 0)
        self.assertIsNotNone(sample.user_ms)

    def test_pin_cpu_is_recorded(self):
        from cpu_xray.profiler import exec_with_counters
        cpu = sorted(os.sched_getaffinity(0))[0]
        try:
            sample = exec_with_counters(["true"], label="t", timeout_s=60, pin_cpu=cpu)
            pair = exec_with_counters(["true"], label="t", timeout_s=60, pin_cpu=sorted(os.sched_getaffinity(0))[:2])
        except RuntimeError as error:
            self.skipTest(f"native runner unavailable: {error}")
        self.assertEqual(sample.pinned_cpus, str(cpu))
        self.assertEqual(pair.exit_code, 0, pair.error)
        self.assertEqual(pair.pinned_cpus, ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:2]))

    def test_cpu_list_normalization(self):
        from cpu_xray.profiler import normalize_cpu_list
        self.assertEqual(normalize_cpu_list("3,1-2"), "1,2,3")
        self.assertEqual(normalize_cpu_list([4, 2, 4]), "2,4")
        self.assertEqual(normalize_cpu_list(0), "0")
        self.assertIsNone(normalize_cpu_list(None))
        for bad in ("", "a", "3-1", "-1", True, [], ["1"]):
            with self.assertRaises(ValueError):
                normalize_cpu_list(bad)


if __name__ == "__main__":
    unittest.main()
