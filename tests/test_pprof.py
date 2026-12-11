"""Tests for the pprof reader (src/cpu_xray/pprof.py)."""
from __future__ import annotations

import gzip
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cpu_xray.pprof import PprofError, analyze_profile, go_package, parse_profile


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, value) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def _packed(values: list[int]) -> bytes:
    return b"".join(_varint(v) for v in values)


def build_profile(stacks: list[tuple[list[tuple[str, str, int]], int]], *, packed: bool = True,
                  default_type: str | None = None) -> bytes:
    """Encode a CPU profile. Each stack is a list of frames (function, file, line), leaf first."""
    strings = [""]

    def s(text: str) -> int:
        if text not in strings:
            strings.append(text)
        return strings.index(text)

    out = bytearray()
    out += _field(1, _field(1, s("samples")) + _field(2, s("count")))
    out += _field(1, _field(1, s("cpu")) + _field(2, s("nanoseconds")))
    functions: dict[tuple[str, str], int] = {}
    locations: dict[tuple[str, str, int], int] = {}
    for frames, value in stacks:
        loc_ids = []
        for name, path, line in frames:
            fid = functions.setdefault((name, path), len(functions) + 1)
            loc_ids.append(locations.setdefault((name, path, line), len(locations) + 1))
            del fid
        values = [value // 10_000_000, value]
        if packed:
            body = _field(1, _packed(loc_ids)) + _field(2, _packed(values))
        else:
            body = b"".join(_field(1, i) for i in loc_ids) + b"".join(_field(2, v) for v in values)
        out += _field(2, body)
    for (name, path, line), lid in locations.items():
        fid = functions[(name, path)]
        out += _field(4, _field(1, lid) + _field(4, _field(1, fid) + _field(2, line)))
    for (name, path), fid in functions.items():
        out += _field(5, _field(1, fid) + _field(2, s(name)) + _field(3, s(name)) + _field(4, s(path)))
    if default_type:
        s(default_type)
    for text in strings:
        out += _field(6, text.encode())
    out += _field(10, 2_000_000_000)
    out += _field(12, 10_000_000)
    if default_type:
        out += _field(14, strings.index(default_type))
    return bytes(out)


STACKS = [
    ([("strings.Index", "/go/src/strings/strings.go", 1100),
      ("example.com/app/parse.Find", "/p/parse/find.go", 12),
      ("main.main", "/p/main.go", 5)], 600_000_000),
    ([("example.com/app/parse.Find", "/p/parse/find.go", 14),
      ("main.main", "/p/main.go", 5)], 200_000_000),
    ([("main.main", "/p/main.go", 7)], 100_000_000),
    ([("runtime.gcBgMarkWorker", "/go/src/runtime/mgc.go", 1400)], 100_000_000),
    ([("github.com/dep/lib.Hash", "/home/u/go/pkg/mod/github.com/dep/lib@v1/hash.go", 3),
      ("main.main", "/p/main.go", 9)], 0),
]


class PprofParseTests(unittest.TestCase):
    def test_packed_and_unpacked_samples_and_gzip(self):
        for packed in (True, False):
            data = build_profile(STACKS, packed=packed)
            for blob in (data, gzip.compress(data)):
                profile = parse_profile(blob)
                self.assertEqual([t for t, _ in profile["sample_types"]], ["samples", "cpu"])
                self.assertEqual(len(profile["samples"]), 5)
                self.assertEqual(profile["samples"][0][1], [60, 600_000_000])
                self.assertEqual(profile["duration_nanos"], 2_000_000_000)

    def test_rejects_non_profiles(self):
        with self.assertRaises(PprofError):
            parse_profile(_field(6, b"x"))
        with self.assertRaises(PprofError):
            parse_profile(b"\x1f\x8bnot gzip")
        with self.assertRaises(PprofError):
            parse_profile(b"\x0a\xff")

    def test_go_package(self):
        self.assertEqual(go_package("github.com/a/b.(*T).M"), "github.com/a/b")
        self.assertEqual(go_package("main.main.func1"), "main")
        self.assertEqual(go_package("strings.Index"), "strings")
        self.assertEqual(go_package("internal/bytealg.IndexByteString"), "internal/bytealg")


class PprofAnalysisTests(unittest.TestCase):
    def _analyze(self, **kwargs):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "go.mod").write_text('module example.com/app // comment\n\ngo 1.22\n')
            return analyze_profile(parse_profile(build_profile(STACKS)), project_root=root, **kwargs)

    def test_library_time_is_charged_to_the_project_caller(self):
        report = self._analyze()
        self.assertEqual(report["sample_type"], "cpu")
        rows = {r["function"]: r for r in report["functions"]}
        self.assertEqual(report["functions"][0]["function"], "example.com/app/parse.Find")
        self.assertEqual(rows["example.com/app/parse.Find"]["attributed_pct"], 80.0)
        self.assertEqual(rows["example.com/app/parse.Find"]["flat_pct"], 20.0)
        self.assertEqual(rows["example.com/app/parse.Find"]["hot_line"], 12)
        self.assertEqual(rows["main.main"]["attributed_pct"], 10.0)
        self.assertEqual(rows["main.main"]["cumulative_pct"], 90.0)
        self.assertNotIn("strings.Index", rows)
        self.assertEqual(report["unattributed_pct"], 10.0)
        self.assertEqual(report["library_leaves"][0], {"function": "strings.Index", "flat_pct": 60.0})

    def test_sample_type_selection(self):
        report = self._analyze(sample_type="samples")
        self.assertEqual(report["sample_type"], "samples")
        with self.assertRaises(PprofError):
            self._analyze(sample_type="alloc_space")
        profile = parse_profile(build_profile(STACKS, default_type="samples"))
        self.assertEqual(analyze_profile(profile)["sample_type"], "samples")

    def test_dependency_modules_are_library_code(self):
        stacks = [([("github.com/dep/lib.Hash", "/home/u/go/pkg/mod/github.com/dep/lib@v1/hash.go", 3),
                    ("main.main", "/p/main.go", 9)], 50)]
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "go.mod").write_text("module example.com/app\n")
            report = analyze_profile(parse_profile(build_profile(stacks)), project_root=Path(td))
        self.assertEqual([r["function"] for r in report["functions"]], ["main.main"])
        self.assertEqual(report["functions"][0]["hot_line"], 9)

    def test_without_a_project_root_everything_but_the_stdlib_is_project(self):
        report = analyze_profile(parse_profile(build_profile(STACKS)))
        self.assertEqual(report["functions"][0]["function"], "example.com/app/parse.Find")

    @unittest.skipUnless(shutil.which("go"), "needs Go")
    def test_real_go_cpu_profile(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "go.mod").write_text("module example.com/hot\n\ngo 1.20\n")
            (root / "main.go").write_text(
                "package main\n\nimport (\n\t\"os\"\n\t\"runtime/pprof\"\n\t\"strings\"\n)\n\n"
                "//go:noinline\nfunc count(hay string) int {\n\tn := 0\n\tfor i := 0; i < 2000; i++ {\n"
                "\t\tn += strings.Index(hay[i%7:], \"needle\")\n\t}\n\treturn n\n}\n\n"
                "func main() {\n\tf, _ := os.Create(os.Args[1])\n\tpprof.StartCPUProfile(f)\n"
                "\thay := strings.Repeat(\"a\", 20000) + \"needle\"\n\ttotal := 0\n"
                "\tfor j := 0; j < 400; j++ {\n\t\ttotal += count(hay)\n\t}\n\tpprof.StopCPUProfile()\n"
                "\tf.Close()\n\tif total == 42 {\n\t\tprintln(total)\n\t}\n}\n")
            env = {"GOFLAGS": "-mod=mod", "GOCACHE": str(root / "cache"), "HOME": td, "PATH": "/usr/bin:/bin",
                   "GOTOOLCHAIN": "local"}
            go = shutil.which("go")
            subprocess.run([go, "build", "-o", "hot", "."], cwd=root, check=True, env=env, capture_output=True)
            subprocess.run([str(root / "hot"), str(root / "cpu.pprof")], cwd=root, check=True, timeout=120)
            report = analyze_profile(parse_profile((root / "cpu.pprof").read_bytes()), project_root=root)
        self.assertEqual(report["sample_type"], "cpu")
        self.assertGreater(report["total"], 0)
        top = report["functions"][0]
        self.assertEqual(top["function"], "main.count")
        self.assertGreater(top["attributed_pct"], 70.0)
        self.assertGreater(top["attributed_pct"], top["flat_pct"])
        self.assertTrue(top["file"].endswith("main.go"))
        # strings.Index runs in internal/... and assembly (indexbytebody), all charged to count.
        self.assertTrue(report["library_leaves"])


if __name__ == "__main__":
    unittest.main()
