"""Tests for Zig pinned-toolchain (.zig-toolchain/zig) and DWARF -Dstrip=false auto-detection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cpu_xray.autopilot import _infer_build_cmd


class ZigAutopilotDetectTests(unittest.TestCase):
    def test_standard_zig_repo_and_comment_mentioning_strip_use_plain_zig(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "build.zig").write_text(
                '// Do not pass "strip" here\npub fn build(b: *std.Build) void {}\n',
                encoding="utf-8",
            )
            cmd, src = _infer_build_cmd(repo, repo / "zig-out" / "bin" / "app")
            self.assertEqual(cmd, "zig build -Doptimize=ReleaseFast")
            self.assertEqual(src, "auto_detected")

    def test_non_executable_zig_toolchain_falls_back_to_system_zig(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".zig-toolchain").mkdir()
            z = repo / ".zig-toolchain" / "zig"
            z.write_text("#!/bin/sh\n", encoding="utf-8")
            z.chmod(0o644)
            (repo / "build.zig").write_text("pub fn build(b: *std.Build) void {}\n", encoding="utf-8")
            cmd, _ = _infer_build_cmd(repo, repo / "zig-out" / "bin" / "app")
            self.assertEqual(cmd, "zig build -Doptimize=ReleaseFast")

    def test_pinned_zig_toolchain_and_strip_option_preserved_for_dwarf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / ".zig-toolchain").mkdir()
            z = repo / ".zig-toolchain" / "zig"
            z.write_text("#!/bin/sh\n", encoding="utf-8")
            z.chmod(0o755)
            (repo / "build.zig").write_text(
                'const strip = b.option(bool, "strip", "Strip symbols") orelse (optimize == .ReleaseFast);\n',
                encoding="utf-8",
            )
            cmd, src = _infer_build_cmd(repo, repo / "zig-out" / "bin" / "sushi")
            self.assertEqual(cmd, "./.zig-toolchain/zig build -Doptimize=ReleaseFast -Dstrip=false")
            self.assertEqual(src, "auto_detected")


if __name__ == "__main__":
    unittest.main()
