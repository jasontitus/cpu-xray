"""Regressions from running cpu-xray on Rust (base64), Zig (zigimg) and Python (Python-Markdown)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from cpu_xray import cachegrind, linux_perf, profiler  # noqa: E402
from cpu_xray.cpu_profiles import CPU_PROFILES  # noqa: E402
from cpu_xray.simd import classify_instruction, lookup_categories, recommend_simd, summarize_instructions  # noqa: E402

RUST_CORE = "/rustc/2d8144b7880597b6e6d3dfd63a9a9efae3f533d3/library/core/src/num/uint_macros.rs"


def _frame(function, file, line):
    return SimpleNamespace(function=function, file=file, line=line)


def _identity(names):
    return {name: name for name in names}


class _FakeImage:
    """A real file with ELF magic so `metadata_for` opens it; metadata is patched."""

    def __enter__(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = str(Path(self.directory.name) / "bench")
        Path(self.path).write_bytes(b"\x7fELF" + b"\0" * 60)
        return self

    def __exit__(self, *exc):
        self.directory.cleanup()

    def script(self, frames_by_sample):
        lines = [f"   1/1      1.000000: PERF_RECORD_MMAP2 1/1: [0x1000(0x10000) @ 0 fe:00 1 2]: r-xp {self.path}"]
        for index, frames in enumerate(frames_by_sample):
            lines.append(f"   1/1      {2 + index}.000000:     100 cpu-clock: ")
            lines.extend(f"\t    {ip:x} {symbol} ({dso or self.path})" for ip, symbol, dso in frames)
            lines.append("")
        return "\n".join(lines) + "\n"


class LibraryInlineFoldingTests(unittest.TestCase):
    def run_hotspots(self, image, chains, frames_by_sample, **options):
        samples, mappings = linux_perf.parse_perf_script(image.script(frames_by_sample))
        metadata = SimpleNamespace(image_uuid="AB" * 10, segments=[(0, 0x10000, 0)], executable_ranges=[])
        with patch.object(linux_perf, "_read_image", return_value=metadata), \
                patch.object(linux_perf, "_symbolize", side_effect=lambda path, addresses: chains), \
                patch.object(linux_perf, "demangle_symbols", side_effect=_identity):
            return linux_perf.hotspots_from_samples(samples, mappings, include_system=True, **options)

    def test_inlined_rust_core_helper_folds_into_project_frame(self):
        chains = {0x10: [_frame("<u64>::swap_bytes", RUST_CORE, 0), _frame("<u64>::to_be", RUST_CORE, 839),
                         _frame("decode_chunk_8", "/src/decode.rs", 303), _frame("decode_quads", "/src/decode.rs", 142)]}
        with _FakeImage() as image:
            entries, _, _ = self.run_hotspots(image, chains, [[(0x1010, "decode_quads", None)]])
        self.assertEqual(entries[0].symbol, "decode_chunk_8")
        self.assertEqual(entries[0].source_location, "decode.rs:303")
        self.assertEqual(entries[0].top_caller, "decode_quads")
        self.assertEqual(entries[0].inlined_library_helpers, [{"function": "<u64>::swap_bytes", "exclusive_pct": 100.0}])

    def test_physical_library_function_is_not_folded(self):
        chains = {0x10: [_frame("core::slice::memchr", RUST_CORE, 10)]}
        with _FakeImage() as image:
            entries, _, _ = self.run_hotspots(image, chains, [[(0x1010, "memchr", None)]])
        self.assertEqual(entries[0].symbol, "core::slice::memchr")
        self.assertEqual(entries[0].inlined_library_helpers, [])

    def test_all_library_chain_keeps_innermost_frame(self):
        chains = {0x10: [_frame("mem.readInt", "/opt/zig-x86_64-linux-0.17.1/lib/std/mem.zig", 5),
                         _frame("flate.Decompress.stream", "/opt/zig-x86_64-linux-0.17.1/lib/std/compress/flate/Decompress.zig", 9)]}
        with _FakeImage() as image:
            entries, _, _ = self.run_hotspots(image, chains, [[(0x1010, "stream", None)]])
        self.assertEqual(entries[0].symbol, "mem.readInt")

    def test_library_source_paths(self):
        for path in (RUST_CORE, "/home/u/.rustup/toolchains/x/lib/rustlib/src/rust/library/core/src/ptr/mod.rs",
                     "/usr/include/c++/13/bits/stl_vector.h", "/usr/lib/llvm-18/include/c++/v1/vector",
                     "/usr/lib/zig/std/mem.zig", "/x/site-packages/ziglang/lib/std/hash/crc.zig",
                     "/opt/zig-x86_64-linux-0.17.1/lib/std/mem.zig"):
            self.assertTrue(linux_perf._is_library_source(path), path)
        for path in ("/src/engine/mod.rs", "/home/u/zigimg/src/formats/png/reader.zig", "", None):
            self.assertFalse(linux_perf._is_library_source(path), path)


class BuildIdTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc") and platform.machine() in ("x86_64", "AMD64"), "x86-64 C compiler required")
    def test_missing_build_id_warns_and_mismatch_skips_dwarf(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "k.c"
            source.write_text("int main(void){return 0;}\n")
            for flag, recorded, expected in (("-Wl,--build-id=none", None, "BUILD_ID_MISSING"),
                                             ("-Wl,--build-id=sha1", "DEADBEEF", "ARTIFACT_IDENTITY_MISMATCH")):
                binary = Path(directory) / f"k{len(flag)}"
                subprocess.run(["cc", flag, str(source), "-o", str(binary)], check=True)
                text = (f"   1/1      1.000000: PERF_RECORD_MMAP2 1/1: [0x400000(0x1000) @ 0 fe:00 1 2]: r-xp {binary}\n"
                        f"   1/1      2.000000:     100 cpu-clock:  400100 main ({binary})\n")
                samples, mappings = linux_perf.parse_perf_script(text)
                with self.subTest(flag=flag), patch.object(linux_perf, "demangle_symbols", side_effect=_identity):
                    _, _, warnings = linux_perf.hotspots_from_samples(
                        samples, mappings, recorded_ids={str(binary): recorded} if recorded else None)
                    self.assertTrue(any(w.startswith(expected) for w in warnings), warnings)
                    if expected == "BUILD_ID_MISSING":
                        self.assertTrue(any("-Wl,--build-id" in w for w in warnings), warnings)

    @unittest.skipUnless(shutil.which("cc") and platform.machine() in ("x86_64", "AMD64"), "x86-64 C compiler required")
    def test_sixteen_byte_build_id_matches_perf_hex(self):
        # perf prints raw hex; cpu-xray formats 16-byte (md5/uuid) ids as UUIDs.
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "k.c"
            source.write_text("int main(void){return 0;}\n")
            binary = Path(directory) / "k"
            subprocess.run(["cc", "-Wl,--build-id=md5", str(source), "-o", str(binary)], check=True)
            with binary.open("rb") as stream:
                on_disk = linux_perf._read_image(stream, "x86_64", require_build_id=False).image_uuid
            self.assertIn("-", on_disk)
            text = (f"   1/1      1.000000: PERF_RECORD_MMAP2 1/1: [0x400000(0x1000) @ 0 fe:00 1 2]: r-xp {binary}\n"
                    f"   1/1      2.000000:     100 cpu-clock:  400100 main ({binary})\n")
            samples, mappings = linux_perf.parse_perf_script(text)
            with patch.object(linux_perf, "demangle_symbols", side_effect=_identity):
                _, _, warnings = linux_perf.hotspots_from_samples(
                    samples, mappings, recorded_ids={str(binary): on_disk.replace("-", "").upper()})
            self.assertFalse(any(w.startswith("ARTIFACT_IDENTITY_MISMATCH") for w in warnings), warnings)

    def test_build_id_spellings(self):
        uuid_form = "DECBB0A0-98AA-8F34-4EF0-594D0D0CA969"
        self.assertTrue(linux_perf.same_build_id("decbb0a098aa8f344ef0594d0d0ca969", uuid_form))
        self.assertTrue(linux_perf.same_build_id("0123456789ABCDEF" + "0" * 24, "0123456789ABCDEF"))  # zero-padded
        self.assertFalse(linux_perf.same_build_id("0123456789ABCDEF" + "1" + "0" * 23, "0123456789ABCDEF"))
        self.assertFalse(linux_perf.same_build_id(None, uuid_form))

    def test_pseudo_mappings_are_not_files(self):
        for path in ("//anon", "[heap]", "/memfd:jit (deleted)", "/tmp/perf-123.map", "/no/such/file"):
            self.assertFalse(linux_perf._is_file_backed(path), path)
        self.assertTrue(linux_perf._is_file_backed(sys.executable))


class PythonAttributionTests(unittest.TestCase):
    PYTHON = "/usr/local/bin/python3.13"

    def test_samples_charge_innermost_python_function(self):
        def stack(*frames):
            return [(0x7000 + index, symbol, dso) for index, (symbol, dso) in enumerate(frames)]

        perf_map = "/tmp/perf-1.map"
        regex = stack(("sre_ucs1_match", self.PYTHON), ("_PyEval_EvalFrameDefault", self.PYTHON),
                      ("py::Proc.apply:/x/markdown/treeprocessors.py", perf_map),
                      ("_PyEval_EvalFrameDefault", self.PYTHON), ("py::Proc.run:/x/markdown/treeprocessors.py", perf_map))
        bytecode = stack(("_PyEval_EvalFrameDefault", self.PYTHON),
                         ("py::Proc.apply:/x/markdown/treeprocessors.py", perf_map),
                         ("_PyEval_EvalFrameDefault", self.PYTHON), ("py::Proc.run:/x/markdown/treeprocessors.py", perf_map))
        startup = stack(("_PyObject_Malloc", self.PYTHON), ("main", self.PYTHON))
        text = ""
        for index, frames in enumerate((regex, bytecode, bytecode, startup)):
            text += f"   1/1      {index + 1}.000000:     100 cpu-clock: \n"
            text += "".join(f"\t    {ip:x} {symbol} ({dso})\n" for ip, symbol, dso in frames) + "\n"
        samples, mappings = linux_perf.parse_perf_script(text)
        with patch.object(linux_perf, "demangle_symbols", side_effect=_identity):
            entries, _, warnings = linux_perf.hotspots_from_samples(samples, mappings, include_system=True)
        top = entries[0]
        self.assertEqual(top.demangled, "Proc.apply")
        self.assertEqual(top.exclusive_pct, 75.0)
        self.assertEqual(top.source_location, "treeprocessors.py")
        self.assertEqual(top.top_caller, "Proc.run")
        self.assertEqual({item["function"] for item in top.inlined_library_helpers}, {"(bytecode)", "sre_ucs1_match"})
        self.assertIn("_PyObject_Malloc", [entry.symbol for entry in entries])  # no Python frame: stays native
        self.assertTrue(any(w.startswith("PYTHON_ATTRIBUTION: 75.0%") for w in warnings), warnings)

    def test_native_extension_called_from_python_keeps_its_row(self):
        perf_map = "/tmp/perf-1.map"
        extension = "/x/site-packages/_speedups.cpython-313-x86_64-linux-gnu.so"
        frames = [("memchr", "/usr/lib/x86_64-linux-gnu/libc.so.6"), ("escape_inner", extension),
                  ("escape", extension), ("_PyObject_Vectorcall", self.PYTHON),
                  ("_PyEval_EvalFrameDefault", self.PYTHON), ("py::render:/x/app.py", perf_map)]
        text = "   1/1      1.000000:     100 cpu-clock: \n" + "".join(
            f"\t    {0x7000 + index:x} {symbol} ({dso})\n" for index, (symbol, dso) in enumerate(frames)) + "\n"
        samples, mappings = linux_perf.parse_perf_script(text)
        with patch.object(linux_perf, "demangle_symbols", side_effect=_identity):
            entries, _, _ = linux_perf.hotspots_from_samples(samples, mappings, include_system=True)
        top = entries[0]
        self.assertEqual(top.symbol, "escape_inner")
        self.assertEqual(top.top_caller, "escape")
        self.assertEqual([item["function"] for item in top.inlined_library_helpers], ["memchr"])
        for name, expected in (("python3.13", False), ("libpython3.12.so.1.0", False), ("libc.so.6", False),
                               ("perf-12.map", False), ("_json.cpython-313-x86_64-linux-gnu.so", True)):
            self.assertEqual(linux_perf._is_extension_dso(name), expected, name)

    def test_python_target_detection(self):
        self.assertIsNone(linux_perf.python_perf_support(["/bin/ls"]))
        info = linux_perf.python_perf_support([sys.executable])
        if Path(sys.executable).name.startswith("python"):
            self.assertIsNotNone(info)
            self.assertEqual(info["version"], f"{sys.version_info[0]}.{sys.version_info[1]}")

    def test_python_function_name_parsing(self):
        self.assertEqual(linux_perf._python_function("py::A.f:/x/a.py"), "A.f")
        self.assertEqual(linux_perf._python_file("py::A.f:/x/a.py"), "a.py")
        self.assertEqual(linux_perf._python_function("py::<module>:<frozen abc>"), "<module>")


class SimdClassificationTests(unittest.TestCase):
    def test_scalar_forms_seen_in_rust_and_zig_hot_loops(self):
        for text in ("movzbl\t(%r14,%rbp), %r12d", "bswapq\t%rcx", "movslq\t%eax, %rcx", "shlxq\t%rax, %rbx, %rcx",
                     "cltq", "crc32b\t%al, %ecx"):
            self.assertEqual(classify_instruction(text, "x86_64")["kind"], "scalar", text)
        self.assertEqual(classify_instruction("movsd\t%xmm0, %xmm1", "x86_64")["kind"], "transfer")

    def test_stack_means_stack_base_register(self):
        def categories(text, isa="x86_64"):
            return classify_instruction(text, isa)["categories"]
        self.assertNotIn("stack", categories("movzbl\t(%r14,%rbp), %r12d"))
        self.assertIn("stack", categories("movq\t0x18(%rsp), %rax"))
        self.assertIn("stack", categories("movl\t%eax, -4(%rbp)"))
        self.assertIn("stack", categories("mov rax, qword ptr [rsp + 0x18]"))
        self.assertNotIn("stack", categories("movq\t%rsp, (%rax)"))
        self.assertEqual(categories("ldrb w8, [x9, x10]", "arm64"), ["indexed_byte_load", "load", "memory"])
        self.assertIn("stack", categories("strb w8, [sp, #4]", "arm64"))

    def test_table_lookup_shapes(self):
        cases = {
            "base64 decode": (["movzbl 0x8(%rdx,%rbx), %ebp", "movzbl (%r14,%rbp), %r12d"], {1: ["byte_table_lookup"]}),
            "base64 encode": (["movq %rdx, %r14", "shrq $0x34, %r14", "andl $0x3f, %r14d", "movzbl (%rdi,%r14), %ebp"],
                              {3: ["byte_table_lookup"]}),
            "crc32 in place": (["movzbl -0x7(%r8,%rdi,1),%r9d", "xor %cl,%r9b", "movzbl %r9b,%r9d", "shr $0x8,%ecx",
                                "xor 0x132c800(,%r9,4),%ecx", "mov %ecx,(%r12)"],
                               {4: ["wide_table_lookup", "table_recurrence"]}),
            "crc32 load then xor": (["movzbl (%rsi), %eax", "xorl %ecx, %eax", "movzbl %al, %eax", "shrl $8, %ecx",
                                     "movl table(,%rax,4), %edx", "xorl %edx, %ecx"],
                                    {4: ["wide_table_lookup", "table_recurrence"]}),
            "paeth row indexing": (["movzbl (%rcx,%r8), %eax", "addq $-0x2, %rsi", "movzbl -0x1(%r9,%r8), %r11d"], {}),
            "intel syntax": (["movzx eax, byte ptr [rdi + rcx]", "movzx edx, byte ptr [r8 + rax]"],
                             {1: ["byte_table_lookup"]}),
        }
        for name, (code, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(lookup_categories(code, "x86_64"), expected)
        arm_crc = ["ldrb w8, [x0], #1", "eor w9, w8, w1", "and w9, w9, #0xff", "ldr w10, [x2, w9, uxtw #2]",
                   "eor w1, w10, w1, lsr #8"]
        self.assertEqual(lookup_categories(arm_crc, "arm64"), {3: ["wide_table_lookup", "table_recurrence"]})

    def test_lookup_shapes_from_review(self):
        x86 = {
            # llvm-objdump Intel puts the scale first; GNU Intel can add a negative displacement.
            "llvm intel scale first": (["movzx ecx, byte ptr [rsi]", "mov eax, dword ptr [rdi + 4*rcx]"],
                                       {1: ["wide_table_lookup"]}),
            "gnu intel negative displacement": (["movzx eax,byte ptr [rdi+rcx*1-0x1]", "movzx eax,byte ptr [rdx+rax*1]"],
                                                {1: ["byte_table_lookup"]}),
            "clang index in base slot": (["movzbl (%rdi,%rsi,1),%r10d", "movzbl (%r10,%r9,1),%r10d"],
                                         {1: ["byte_table_lookup"]}),
            "non-pie symbol displacement": (["movzbl (%rdi),%eax", "movzbl table(%rax),%eax"], {1: ["byte_table_lookup"]}),
            "unlinked object relocation": (["movzbl (%rdi),%r8d", "movzbl 0x0(%r8),%r8d"], {1: ["byte_table_lookup"]}),
            "test does not write the index": (["movzbl (%rdi,%rcx,1),%r9d", "test %r9b,%r9b", "js 10",
                                               "movzbl (%r8,%r9,1),%r9d"], {3: ["byte_table_lookup"]}),
            "word index is not a byte lookup": (["movzx ecx,word ptr [rsi]", "movzx eax,word ptr [rdi+rcx*2]"], {}),
            "rip-relative is not a table index": (["movzbl (%rdi),%eax", "movzbl 0x10(%rip),%ecx"], {}),
            "entry width from load size": (["and $0xf8,%eax", "mov (%rcx,%rax,1),%rdx"], {1: ["wide_table_lookup"]}),
            "prefixed tls load writes the base": (["data16 data16 mov rax,qword ptr fs:0x0", "lea r14,[rax-0x30]",
                                                   "movzx eax,byte ptr [rax-0x28]"], {}),
            "unsuffixed att byte mov": (["movzbl (%rdi),%eax", "mov (%rcx,%rax,1),%dl"], {1: ["byte_table_lookup"]}),
        }
        for name, (code, expected) in x86.items():
            with self.subTest(name):
                self.assertEqual(lookup_categories(code, "x86_64"), expected)
        arm = {
            "index in base slot": (["ldrb w9,[x0],#1", "ldrb w10,[x9,x8]"], {1: ["byte_table_lookup"]}),
            "cmp does not write the index": (["ldrb w9,[x0,#1]", "cmp w9,#0x7f", "b.hi 10", "ldrb w9,[x8,x9]"],
                                             {3: ["byte_table_lookup"]}),
            "ldurb is a byte load": (["ldurb w9,[x0,#-1]", "ldrb w9,[x8,x9]"], {1: ["byte_table_lookup"]}),
        }
        for name, (code, expected) in arm.items():
            with self.subTest(name):
                self.assertEqual(lookup_categories(code, "arm64"), expected)

    def test_unfamiliar_addresses_never_raise(self):
        code = ["mov eax, dword ptr [rdi + 4*rcx]", "movzx eax,byte ptr [rdi+rcx*1-0x1]", "mov eax, dword ptr fs:[0x28]",
                "lea rax, [rip + 0x1234]", "mov eax, dword ptr [rdi + 2*rcx + table]", "mov rax, qword ptr [8*rcx]"]
        summarize_instructions(code, "x86_64")
        self.assertNotIn("indexed_byte_load", classify_instruction("movzx eax, byte ptr [rdi + 8]", "x86_64")["categories"])
        self.assertNotIn("indexed_byte_load", classify_instruction("movzx eax, word ptr [rdi + rcx]", "x86_64")["categories"])
        self.assertIn("indexed_byte_load", classify_instruction("movzx eax, byte ptr [rdi + rcx]", "x86_64")["categories"])

    def test_recommendations_follow_lookup_evidence(self):
        cpu = CPU_PROFILES["intel_emeraldrapids"] if "intel_emeraldrapids" in CPU_PROFILES else next(
            profile for profile in CPU_PROFILES.values() if profile.isa == "x86_64")
        decode = summarize_instructions(["movzbl 0x8(%rdx,%rbx), %ebp", "movzbl (%r14,%rbp), %r12d"], "x86_64")
        self.assertIn("simd_byte_table_lookup", [r["id"] for r in recommend_simd(decode, cpu, "static")])
        vectorized = summarize_instructions(["movzbl 0x8(%rdx,%rbx), %ebp", "movzbl (%r14,%rbp), %r12d",
                                             "vpshufb %ymm1, %ymm2, %ymm3"], "x86_64")
        self.assertNotIn("simd_byte_table_lookup", [r["id"] for r in recommend_simd(vectorized, cpu, "static")])
        crc = summarize_instructions(["movzbl -0x7(%r8,%rdi,1),%r9d", "xor %cl,%r9b", "movzbl %r9b,%r9d",
                                      "shr $0x8,%ecx", "xor 0x132c800(,%r9,4),%ecx"], "x86_64")
        ids = [r["id"] for r in recommend_simd(crc, cpu, "static")]
        self.assertIn("simd_table_recurrence", ids)
        self.assertNotIn("simd_byte_table_lookup", ids)
        row = summarize_instructions(["movzbl (%rcx,%r8), %eax", "addb %al, (%rdi,%r8)"], "x86_64")
        self.assertFalse({"simd_byte_table_lookup", "simd_table_recurrence"} & {r["id"] for r in recommend_simd(row, cpu, "static")})


def _cpu(task_ms, pmu_ok=False):
    return profiler.ExecSample("x", 0, task_ms, 0, 0, 0.0, None, None, 1.0, pmu_ok=pmu_ok, task_clock_ms=task_ms)


class CPUTimeVerdictTests(unittest.TestCase):
    def test_paired_interval_decides_despite_high_pooled_cv(self):
        # Rounds drift together (2x spread) but every pair shows the candidate 2.3x slower.
        base, cand = [], []
        for level in (100, 160, 110, 150, 120, 140, 105, 155, 130, 135):
            base.append(_cpu(level))
            cand.append(_cpu(level * 2.3))
        result = profiler._cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.03)
        self.assertGreater(result["noise_cv_pct"], 8.0)
        self.assertEqual(result["verdict"], "CPU_TIME_REGRESSION")
        self.assertEqual(result["verdict_basis"], "paired_interval")

    def test_interval_straddling_threshold_is_noisy(self):
        # Per-round speedups 1.00, 1.06, 0.98, 1.08, 1.01: the interval spans the 1.03 threshold.
        base = [_cpu(100.0)] * 10
        cand = [_cpu(v) for v in (100, 100, 94.3, 94.3, 102, 102, 92.6, 92.6, 99, 99)]
        result = profiler._cpu_time_evidence(base, cand, fixed_work=True, min_meaningful_speedup=1.03)
        self.assertEqual(result["verdict"], "CPU_TIME_NOISY")


def _abba_rounds(base_ms, cand_ms, rounds=5):
    """Samples in run order: even rounds run B,C,C,B and odd rounds C,B,B,C."""
    out = []
    for index in range(rounds):
        b, c = _cpu(base_ms), _cpu(cand_ms)
        out += [b, c, c, b] if index % 2 == 0 else [c, b, b, c]
    return out


class NoPmuControlTests(unittest.TestCase):
    def compare(self, samples, rounds=5):
        with patch.object(profiler, "query_host_status", return_value={"ok": True, "quiet_for_timing": True}), \
                patch.object(profiler, "exec_with_counters", side_effect=samples):
            return profiler.run_abba_comparison(["base"], ["cand"], warmup=False, rounds=rounds,
                                                fixed_work=True, control=True)

    def test_too_few_rounds_is_inconclusive_not_failed(self):
        aa = [_cpu(100) for _ in range(12)]
        result = self.compare(aa + _abba_rounds(100, 66, rounds=3) + aa, rounds=3)
        self.assertEqual(result.cpu_time_evidence["verdict"], "CPU_TIME_CONTROL_INCONCLUSIVE")
        self.assertTrue(all(item["passed"] is None for item in result.cpu_time_evidence["aa_controls"].values()))

    def test_effect_whose_bound_is_inside_control_spread_is_noise(self):
        def rounds(candidate_values):
            out = []
            for index, value in enumerate(candidate_values):
                b, c = _cpu(100), _cpu(value)
                out += [b, c, c, b] if index % 2 == 0 else [c, b, b, c]
            return out
        aa = rounds([94, 106, 95, 105, 100])  # unbiased, but identical runs drift about 6%
        result = self.compare(aa + rounds([96, 90, 96, 90, 96]) + aa)
        evidence = result.cpu_time_evidence
        self.assertTrue(all(item["passed"] for item in evidence["aa_controls"].values()))
        interval = evidence["speedup_95pct_interval"]
        resolution = max(item["resolution"] for item in evidence["aa_controls"].values())
        # Clear of 1.0 and partly above the control's spread, but its lower bound is inside it.
        self.assertGreater(interval["lower"], 1.03)
        self.assertLess(interval["lower"], 1.0 + resolution)
        self.assertGreater(interval["upper"], 1.0 + resolution)
        self.assertEqual(evidence["verdict"], "CPU_TIME_WITHIN_CONTROL_NOISE")

    def test_cpu_time_control_lets_candidate_be_measured(self):
        aa = [_cpu(100 + (index % 3)) for index in range(20)]
        result = self.compare(aa + _abba_rounds(100, 80) + aa)
        self.assertEqual(result.verdict, "HARDWARE_EVIDENCE_UNAVAILABLE")  # never a hardware acceptance
        self.assertFalse(profiler.accepts_optimization(result, parity_passed=True))
        evidence = result.cpu_time_evidence
        self.assertEqual(set(evidence["aa_controls"]), {"before", "after"})
        self.assertTrue(all(item["passed"] for item in evidence["aa_controls"].values()))
        self.assertEqual(evidence["verdict"], "CPU_TIME_FASTER")

    def test_biased_cpu_time_control_fails_the_cpu_verdict(self):
        biased = _abba_rounds(100, 90)  # identical binaries, yet B is consistently slower
        result = self.compare(biased + _abba_rounds(100, 80) + biased)
        self.assertEqual(result.cpu_time_evidence["verdict"], "CPU_TIME_CONTROL_FAILED")

    def test_without_cpu_time_the_control_still_fails_closed(self):
        samples = [replace(_cpu(100), task_clock_ms=None) for _ in range(20)]
        result = self.compare(samples)
        self.assertEqual(result.verdict, "CONTROL_FAILED")
        self.assertEqual(result.samples, [])
        self.assertIn("neither cycles nor CPU time (`cpu-xray doctor` says why)", " ".join(result.warnings))


class CachegrindDisplayTests(unittest.TestCase):
    def test_display_file_is_unambiguous(self):
        self.assertEqual(cachegrind._display_file("/src/engine/general_purpose/mod.rs"), "engine/general_purpose/mod.rs")
        self.assertEqual(cachegrind._display_file("/rustc/2d8144b7880597b6e6d3dfd63a9a9efae3f533d3/library/core/src/slice/mod.rs"),
                         "[lib] src/slice/mod.rs")

    def test_render_comparison(self):
        result = {
            "available": True,
            "baseline": {"command": ["base"], "totals": {"Ir": 1000, "Bc": 100}},
            "candidate": {"command": ["cand"], "totals": {"Ir": 900, "Bc": 20}},
            "ratios_cand_over_base": {"Ir": 0.9, "Bc": 0.2},
            "function_deltas": [{"function": "f", "file": "a/b.c", "ir_delta": -100, "bcm_delta": 0,
                                 "d1mr_delta": 0, "complete": False}],
            "function_delta_scope": "scope", "limitations": ["limit"],
        }
        text = cachegrind.render_comparison(result)
        self.assertIn("| instructions (Ir) | 1,000 | 900 | 0.900x |", text)
        self.assertIn("| -100 | +0 | +0 | `f` | `a/b.c` |", text)
        self.assertIn("inlining changed", text)


if __name__ == "__main__":
    unittest.main()


class LibraryTimeAttributionTests(unittest.TestCase):
    """Field trial on GNU sort: 52% of samples were in libc `memcmp`, all called from `compare`."""

    LIBC = "/usr/lib/x86_64-linux-gnu/libc.so.6"
    SORT = "/opt/coreutils/src/sort"

    def _hotspots(self, stacks, **options):
        text = ""
        for index, frames in enumerate(stacks):
            text += f"   1/1      {index + 1}.000000:     100 cpu-clock: \n"
            text += "".join(f"\t    {0x7000 + depth:x} {symbol} ({dso})\n"
                            for depth, (symbol, dso) in enumerate(frames)) + "\n"
        samples, mappings = linux_perf.parse_perf_script(text)
        with patch.object(linux_perf, "demangle_symbols", side_effect=_identity):
            return linux_perf.hotspots_from_samples(samples, mappings, **options)

    def stacks(self):
        memcmp = [("__memcmp_evex_movbe", self.LIBC), ("compare", self.SORT), ("mergelines", self.SORT)]
        plt = [("_init", self.SORT), ("compare", self.SORT), ("mergelines", self.SORT)]
        kernel = [("clear_page_erms", "[kernel.kallsyms]"), ("asm_exc_page_fault", "[kernel.kallsyms]"),
                  ("fillbuf", self.SORT), ("sort", self.SORT)]
        own = [("compare", self.SORT), ("mergelines", self.SORT)]
        orphan = [("_dl_relocate_object", "/usr/lib64/ld-linux-x86-64.so.2")]
        return [memcmp, memcmp, memcmp, plt, kernel, own, orphan]

    def test_library_and_kernel_time_is_charged_to_the_project_caller(self):
        entries, _, warnings = self._hotspots(self.stacks(), attribute_library=True)
        rows = {entry.symbol: entry for entry in entries}
        self.assertEqual(entries[0].symbol, "compare")
        self.assertAlmostEqual(rows["compare"].exclusive_pct, 100 * 5 / 7, places=1)
        self.assertEqual(rows["compare"].top_caller, "mergelines")
        helpers = {item["function"] for item in rows["compare"].inlined_library_helpers}
        self.assertEqual(helpers, {"__memcmp_evex_movbe", "(PLT call stub)"})
        self.assertEqual(rows["fillbuf"].inlined_library_helpers[0]["function"], "asm_exc_page_fault")
        self.assertNotIn("__memcmp_evex_movbe", rows)
        self.assertNotIn("_init", rows)
        self.assertTrue(any(w.startswith("LIBRARY_TIME_ATTRIBUTED: 71.4%") for w in warnings), warnings)
        # A sample with no project frame cannot be attributed and stays hidden as system time.
        self.assertNotIn("_dl_relocate_object", rows)
        self.assertTrue(any(w.startswith("SYSTEM_FRAMES_HIDDEN: 14.3%") for w in warnings), warnings)

    def test_default_keeps_raw_leaf_frames(self):
        entries, _, warnings = self._hotspots(self.stacks(), include_system=True)
        self.assertEqual(entries[0].symbol, "__memcmp_evex_movbe")
        self.assertFalse(any(w.startswith("LIBRARY_TIME_ATTRIBUTED") for w in warnings))
