"""File:line selection preserves invocation paths and active source identity."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from cpu_xray.c_context import CPreprocessingError
from cpu_xray.hotspot import extract_optimization_chunk


class RelativeSelectorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.invocation = self.root / "invocation"
        self.invocation.mkdir()
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.invocation)

    def source(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def test_rust_explicit_paths_and_unambiguous_suffixes(self):
        source = self.source("invocation/src/file.rs", "pub fn selected() -> u32 {\n    7\n}\n")
        for selector in (f"{source}:2", "./src/file.rs:2", "../invocation/src/file.rs:2",
                         "file.rs:2", "src/file.rs:2"):
            with self.subTest(selector=selector):
                chunk = extract_optimization_chunk(source.parent, selector)
                self.assertEqual(chunk.file_path, str(source))
                self.assertEqual(chunk.target_function, "selected")
                self.assertEqual((chunk.start_line, chunk.end_line), (1, 3))

    def test_rust_parent_path_is_relative_to_invocation_not_source_root(self):
        source = self.source("neighbor/src/file.rs", "pub fn selected() -> u32 { 11 }\n")
        chunk = extract_optimization_chunk(source.parent, "../neighbor/src/file.rs:1")
        self.assertEqual(chunk.file_path, str(source))
        self.assertIn("11", chunk.function_source)

    def test_rust_duplicate_suffix_requires_explicit_path_even_when_cwd_matches(self):
        first = self.source("invocation/src/file.rs", "pub fn first() -> u32 { 1 }\n")
        self.source("other/src/file.rs", "pub fn second() -> u32 { 2 }\n")
        for selector in ("file.rs:1", "src/file.rs:1"):
            with self.subTest(selector=selector), self.assertRaisesRegex(ValueError, "Ambiguous source location"):
                extract_optimization_chunk(self.root, selector)
        for selector in (f"{first}:1", "./src/file.rs:1"):
            with self.subTest(selector=selector):
                self.assertEqual(extract_optimization_chunk(self.root, selector).target_function, "first")

    def test_missing_rust_locations_do_not_fall_back_to_suffix_or_function(self):
        source = self.source("neighbor/src/file.rs", "pub fn selected() -> u32 { 11 }\n")
        for selector in ("./src/file.rs:1", "../missing/src/file.rs:1", "file.rs:99", "file.rs:0", ":1",
                         f"{self.root}/missing/src/file.rs:1"):
            with self.subTest(selector=selector), self.assertRaisesRegex(ValueError, "not found"):
                extract_optimization_chunk(source.parent, selector)

    def test_mixed_tree_uses_same_rust_location_resolution(self):
        source = self.source("mixed/src/file.rs", "pub fn selected() -> u32 { 17 }\n")
        self.source("mixed/native.c", "int native(void) { return 9; }\n")
        for selector in (f"{source}:1", "../mixed/src/file.rs:1", "src/file.rs:1"):
            with self.subTest(selector=selector):
                chunk = extract_optimization_chunk(source.parent.parent, selector)
                self.assertEqual(chunk.language, "rust")
                self.assertEqual(chunk.file_path, str(source))
        self.source("mixed/other/src/file.rs", "pub fn other() -> u32 { 3 }\n")
        with self.assertRaisesRegex(ValueError, "Ambiguous source location"):
            extract_optimization_chunk(source.parent.parent, "src/file.rs:1")
        for selector in ("./src/file.rs:1", "ile.rs:1", "src/file.rs:99"):
            with self.subTest(selector=selector), self.assertRaises((ValueError, CPreprocessingError)):
                extract_optimization_chunk(source.parent.parent, selector)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_c_preprocessing_paths_use_invocation_not_compile_database_cwd(self):
        source = self.source("lz4/lib/lz4hc.c", "#if MODE == 2\nint selected(void) { return 22; }\n#else\nint selected(void) { return 11; }\n#endif\n")
        build = self.root / "build"
        build.mkdir()
        database = build / "compile_commands.json"
        database.write_text(json.dumps([{
            "directory": str(build), "file": str(source),
            "arguments": ["clang", "-DMODE=2", "-c", str(source), "-o", "work.o"],
        }]))
        for selector in (f"{source}:2", "../lz4/lib/lz4hc.c:2", "lib/lz4hc.c:2"):
            with self.subTest(selector=selector):
                chunk = extract_optimization_chunk(source, selector, compile_commands=database)
                self.assertEqual(chunk.file_path, str(source))
                self.assertEqual(chunk.start_line, 2)
                self.assertIn("return 22", chunk.function_source)
                self.assertNotIn("return 11", chunk.function_source)
        for selector in ("../lz4/lib/lz4hc.c:4", "./lib/lz4hc.c:2", "../missing/lz4hc.c:2"):
            with self.subTest(selector=selector), self.assertRaisesRegex(CPreprocessingError, "not found"):
                extract_optimization_chunk(source, selector, compile_commands=database)

    @unittest.skipUnless(shutil.which("clang"), "clang required")
    def test_c_duplicate_header_suffixes_and_explicit_dot_path(self):
        first = self.source("invocation/a/shared.h", "static int first(void) { return 1; }\n")
        second = self.source("invocation/b/shared.h", "static int second(void) { return 2; }\n")
        source = self.source("invocation/work.c", '#include "a/shared.h"\n#include "b/shared.h"\nint work(void) { return first() + second(); }\n')
        with self.assertRaisesRegex(CPreprocessingError, "Ambiguous source location"):
            extract_optimization_chunk(source, "shared.h:1")
        for selector, expected in ((f"{first}:1", "first"), ("./a/shared.h:1", "first"),
                                   ("a/shared.h:1", "first"), (f"{second}:1", "second"),
                                   ("../invocation/b/shared.h:1", "second")):
            with self.subTest(selector=selector):
                chunk = extract_optimization_chunk(source, selector)
                self.assertEqual(chunk.target_function, expected)
                self.assertIn(f"int {expected}(void)", chunk.function_source)
        with self.assertRaisesRegex(CPreprocessingError, "not found"):
            extract_optimization_chunk(source, "./shared.h:1")
