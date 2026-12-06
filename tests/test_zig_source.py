import tempfile
import unittest
from pathlib import Path

from cpu_xray.zig_source import extract_zig_chunk, index_zig_source


class ZigSourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def source(self, text, name="text.zig"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_top_level_blocks_do_not_hide_following_functions(self):
        path = self.source('''test "before" { const hidden = struct { fn inner() void {} }; }
comptime { const text = "fn fake() void {}"; }
pub fn work() usize { return 7; }
''')
        chunk = extract_zig_chunk(path, "work")
        self.assertEqual(chunk.function_source, "pub fn work() usize { return 7; }")
        self.assertEqual([item.name for item in index_zig_source(path)], ["work"])

    def test_static_index_keeps_zig_top_level_functions_without_guessing_tables(self):
        path = self.source('''const table = [_]u8{ 1, 2, 3 };
inline fn work(data: []const u8) usize {
    var total: usize = 0;
    for (data) |b| total += b;
    return total;
}
''')
        items = index_zig_source(path)
        self.assertEqual([(item.kind, item.name) for item in items], [("fn", "work")])
        self.assertTrue(items[0].is_inline)
        self.assertEqual((items[0].start_line, items[0].end_line), (2, 6))
        self.assertIsNone(items[0].estimated_bytes)

    def test_static_index_rejects_unsupported_generic_definitions(self):
        path = self.source("fn work(comptime T: type) type { return T; }")
        with self.assertRaisesRegex(ValueError, "Generic"):
            index_zig_source(path)

    def test_normalizer_excerpt_preserves_language_and_dependencies_limit(self):
        path = self.source('''const std = @import("std");
const tables = @import("tables.zig");
pub fn normalize(allocator: std.mem.Allocator, text: []const u8) !?[]u8 {
    for (text) |b| { if (b >= 0x80) break; } else return null;
    var cps = std.ArrayList(u21).empty;
    defer cps.deinit(allocator);
    return try allocator.dupe(u8, text);
}
''')
        chunk = extract_zig_chunk(path, "text.normalize")
        self.assertEqual(chunk.language, "zig")
        self.assertEqual((chunk.start_line, chunk.end_line), (3, 8))
        self.assertTrue(chunk.function_source.startswith("pub fn normalize"))
        self.assertFalse(chunk.preprocessing_provenance["dependencies_resolved"])
        self.assertFalse(chunk.preprocessing_provenance["synthetic_compilation_available"])
        self.assertFalse(chunk.preprocessing_provenance["source_equivalence_verified"])
        self.assertFalse(chunk.preprocessing_provenance["spliceable"])

    def test_literals_comments_and_multiline_strings_do_not_end_function(self):
        path = self.source(r'''// fn fake() void { }
pub fn real() void {
    const a = "} fn fake() void { \\\"";
    const b = '}'; // } fn fake() void {}
    const c =
        \\ } fn fake() void { "
        \\ literal text
    ;
    _ = .{a, b, c};
}
fn next() void {}
''')
        chunk = extract_zig_chunk(path, "real")
        self.assertEqual(chunk.end_line, 10)
        self.assertIn("_ = .{a, b, c};", chunk.function_source)
        self.assertNotIn("fn next", chunk.function_source)

    def test_duplicate_names_need_unique_file_location(self):
        a = self.source("pub fn hash() u64 { return 7; }\n", "a/hash.zig")
        self.source("pub fn hash() u64 { return 8; }\n", "b/hash.zig")
        for target in ("hash", "hash.hash", "hash.zig:1"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "Ambiguous"):
                extract_zig_chunk(self.root, target)
        chunk = extract_zig_chunk(self.root, f"{a}:1")
        self.assertIn("return 7", chunk.function_source)

    def test_exact_names_only_and_unsampled_locations_do_not_retarget(self):
        path = self.source("// gap\nfn hashLong() u64 { return 7; }\n")
        for target in ("hash", "other.hashLong", "text.hashLong__func_42", f"{path}:1", f"{path}:0"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                extract_zig_chunk(path, target)

    def test_nested_methods_are_not_mistaken_for_top_level_functions(self):
        path = self.source('''const Container = struct {
    pub fn hash() u64 { return 5; }
};
fn hash() u64 { return 7; }
''')
        self.assertIn("return 7", extract_zig_chunk(path, "hash").function_source)
        for target in ("Container.hash", f"{path}:2"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                extract_zig_chunk(path, target)

    def test_unsupported_generic_nested_and_aggregate_signatures_fail_closed(self):
        for source in (
            "fn work(comptime T: type, a: T) T { return a; }",
            "fn work(a: anytype) void { _ = a; }",
            "fn work() type { return struct {}; }",
            "fn work() struct { x: u8 } { return .{.x = 1}; }",
            "fn work() void { const C = struct { fn inner() void {} }; _ = C; }",
            'fn @"work"() void {}',
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                extract_zig_chunk(self.source(source), "work")

    def test_malformed_source_fails_without_partial_excerpt(self):
        for source in (
            "fn good() void {} fn bad() void {",
            'fn good() void { const text = "unterminated; }',
            "fn good() void { const a = [); }",
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                extract_zig_chunk(self.source(source), "good")

    def test_extern_declaration_is_not_a_body(self):
        path = self.source("extern fn work() void;\nfn other() void {}\n")
        with self.assertRaises(ValueError):
            extract_zig_chunk(path, "work")


if __name__ == "__main__":
    unittest.main()
