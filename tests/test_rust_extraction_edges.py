"""Regression cases for conservative Rust source footprints."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cpu_xray.hotspot import extract_optimization_chunk, index_source_tree
from cpu_xray import cli
from cpu_xray.autotuner import build_llm_optimization_prompt


class TestRustExtractionEdges(unittest.TestCase):
    def test_duplicate_names_require_unambiguous_source_location(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for folder, value in (("a", 1), ("b", 2)):
                path = root / folder / "kernel.rs"
                path.parent.mkdir()
                path.write_text(f"pub fn hot() -> u8 {{ {value} }}\n")
            with self.assertRaisesRegex(ValueError, "Ambiguous Rust"):
                extract_optimization_chunk(root, "hot")
            with self.assertRaisesRegex(ValueError, "Ambiguous source location"):
                extract_optimization_chunk(root, "kernel.rs:1")
            chunk = extract_optimization_chunk(root, f"{root / 'b' / 'kernel.rs'}:1")
            self.assertEqual(chunk.file_path, str((root / "b" / "kernel.rs").resolve()))
            self.assertIn("{ 2 }", chunk.function_source)

    def test_explicit_wrapper_is_not_retargeted_to_unresolved_callee(self):
        chunk = self.chunk("""
pub fn walk(input: &[u8]) -> u8 { remote::hot(input) }
mod unrelated {
    pub fn hot(input: &[u8]) -> u8 {
        let mut result = 0;
        for &value in input { result ^= value; }
        result
    }
}
""")
        self.assertIn("remote::hot(input)", chunk.function_source)
        self.assertNotIn("for &value", chunk.function_source)

    def test_rust_entry_file_keeps_sibling_module_functions_in_prompts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entry = root / "lib.rs"
            entry.write_text("mod kernel;\n")
            (root / "kernel.rs").write_text(
                "#[inline]\npub fn helper(value: u8) -> u8 { value ^ 3 }\n"
                "pub fn hot(input: &[u8]) -> u8 {\n"
                "    let mut sum = 0;\n"
                "    for &value in input { sum ^= helper(value); }\n"
                "    sum\n}\n"
            )
            prompt = build_llm_optimization_prompt(
                entry, "hot", target_cpus=["local"], include_full_dossier=False,
            )
            self.assertIn("fn hot(", prompt)
            self.assertIn("fn helper(", prompt)
            output = StringIO()
            with redirect_stdout(output):
                status = cli.main([
                    "prompt", str(entry), "--function", "hot", "--cpus", "local", "--lean",
                ])
            self.assertEqual(status, 0)
            self.assertIn("fn hot(", output.getvalue())
            self.assertIn("fn helper(", output.getvalue())

    def chunk(self, source, name="walk"):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "kernel.rs"
            path.write_text(source)
            return extract_optimization_chunk(path, name)

    def test_constants_resolve_in_selected_module(self):
        source = '''
mod first {
    const HASH_LOG: usize = 10;
}
mod second {
    const HASH_LOG: usize = 18;
    pub fn walk(table: &[u32; 1 << HASH_LOG]) {
        for item in table { consume(item); }
    }
}
'''
        chunk = self.chunk(source)
        self.assertEqual(chunk.table_footprints, {"parameter:table": 1048576})

    def test_ambiguous_and_generic_constants_remain_unknown(self):
        for declarations, signature in [
            ("const N: usize = 4;\nconst N: usize = 8;", "walk(table: &[u32; N])"),
            ("const N: usize = 4;", "walk<const N: usize>(table: &[u32; N])"),
            ("mod unrelated { const N: usize = 4; }", "walk(table: &[u32; N])"),
        ]:
            with self.subTest(signature=signature, declarations=declarations):
                chunk = self.chunk(declarations + "\nfn " + signature + " { for x in table { consume(x); } }")
                self.assertEqual(chunk.table_footprints, {})

    def test_callback_comment_and_return_arrays_are_not_parameters(self):
        chunk = self.chunk('''
fn walk(callback: fn(table: &[u32; 262144]),
        /* phantom: &[u32; 262144], */ actual: &[u16; 32]) -> [u8; 100] {
    for x in actual { consume(x); }
    [0; 100]
}
''')
        self.assertEqual(chunk.table_footprints, {"parameter:actual": 64})

    def test_comment_delimiters_do_not_hide_function_or_invent_functions(self):
        source = '''
/* outer /* fn fake() { */ still comment } */
const TEXT: &str = r#"fn imaginary() { [ }"#;
fn walk(n: usize /* range [0, limit) */, table: &[u32; 8]) {
    for x in table { consume(x); }
}
'''
        with TemporaryDirectory() as directory:
            path = Path(directory) / "kernel.rs"
            path.write_text(source)
            names = [item.name for item in index_source_tree(path) if item.kind == "fn"]
        self.assertEqual(names, ["walk"])
        self.assertEqual(self.chunk(source).table_footprints, {"parameter:table": 32})

    def test_masking_preserves_referenced_literal_source(self):
        chunk = self.chunk('''
const MAGIC: &[u8; 4] = b"test";
fn walk() { for x in MAGIC { consume(x); } }
''')
        self.assertIn('const MAGIC: &[u8; 4] = b"test";', chunk.referenced_consts)

    def test_impl_constants_do_not_shadow_module_names(self):
        for impl_header, expected in [
            ("impl Widget", {"parameter:table": 16}),
            ("impl Widget<[u8; 16]>", {"parameter:table": 16}),
            ("impl Widget<{ 2 + 2 }>", {"parameter:table": 16}),
            ("impl<const N: usize> Widget<N>", {}),
        ]:
            with self.subTest(impl_header=impl_header):
                chunk = self.chunk('''
const N: usize = 4;
''' + impl_header + ''' {
    const N: usize = 8;
    fn walk(table: &[u32; N]) {
        for x in table { consume(x); }
    }
}
''')
                self.assertEqual(chunk.table_footprints, expected)

    def test_unrelated_duplicate_structs_do_not_hide_unique_tables(self):
        chunk = self.chunk('''
mod first { struct State { a: [u8; 4] } }
mod second { struct State { a: [u8; 8] } }
struct Tables { a: [u32; 32] }
fn walk(table: &Tables) { for x in &table.a { consume(x); } }
''')
        self.assertEqual(chunk.table_footprints, {"Tables": 128})

    def test_opaque_return_type_is_not_an_impl_scope(self):
        chunk = self.chunk('''
const N: usize = 4;
fn outer() -> impl Iterator<Item = u32> {
    const N: usize = 8;
    fn walk(table: &[u32; N]) {
        for x in table { consume(x); }
    }
    [1].into_iter()
}
''')
        self.assertEqual(chunk.table_footprints, {"parameter:table": 32})
