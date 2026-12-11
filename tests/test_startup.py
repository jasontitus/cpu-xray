from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

from cpu_xray.startup import (_package_key, analyze_startup, import_chains, interpreter_command, parse_importtime,
                              parse_loader_statistics, python_interpreter, render_startup)

IMPORTTIME = """\
import time: self [us] | cumulative | imported package
import time:       212 |        212 |   _io
import time:        49 |         49 |       _json
import time:       379 |        427 |     json.scanner
import time:       496 |       7215 |   json.decoder
import time:       193 |       7821 | json
some program output on stderr
"""

LOADER = """\
     14567:\t
     14567:\truntime linker statistics:
     14567:\t  total startup time in dynamic loader: 211127 cycles
     14567:\t            time needed for relocation: 31845 cycles (15.0%)
     14567:\t                 number of relocations: 774
     14567:\t      number of relocations from cache: 8
     14567:\t           time needed to load objects: 37480 cycles (17.7%)
     14567:\truntime linker statistics:
     14567:\t           final number of relocations: 774
"""


VENDORED_IMPORTTIME = """\
import time: self [us] | cumulative | imported package
import time:       100 |        100 |           tool._vendor.rich.text
import time:      3000 |       3000 |           asyncio
import time:      5900 |       9000 |         tool._vendor.rich.console
import time:       500 |       9500 |       tool.utils.logging
import time:       200 |       9700 |     tool.utils
import time:       300 |      10000 | tool.cli
"""


class StartupParsingTests(unittest.TestCase):
    def test_importtime_depths(self):
        rows = {r["module"]: r for r in parse_importtime(IMPORTTIME)}
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows["json"]["depth"], 0)
        self.assertEqual(rows["json.decoder"]["depth"], 1)
        self.assertEqual(rows["_json"]["depth"], 3)
        self.assertEqual(rows["json"]["cumulative_us"], 7821)

    def test_loader_statistics(self):
        self.assertEqual(parse_loader_statistics(LOADER), [
            {"total_cycles": 211127, "relocation_cycles": 31845, "relocations": 774, "load_cycles": 37480}])

    def test_interpreter_detection(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "tool"
            script.write_text("#!/usr/bin/env python3\nprint(1)\n")
            native = Path(td) / "native"
            native.write_bytes(b"\x7fELF")
            self.assertTrue(python_interpreter([str(script)]).endswith("python3"))
            self.assertIsNone(python_interpreter([str(native)]))
            self.assertEqual(python_interpreter(["./tool"], cwd=td), python_interpreter([str(script)]))
        self.assertIsNotNone(python_interpreter(["python3", "-c", "pass"]))
        self.assertEqual(interpreter_command(["python3", "-S", "-X", "dev", "tool.py", "-v"])[1:], ["-S", "-X", "dev"])
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "tool"
            script.write_text("#!/usr/bin/env -S python3 -E\n")
            self.assertEqual(interpreter_command([str(script)])[1:], ["-E"])


    def test_import_chains_name_the_importer_across_packages(self):
        rows = parse_importtime(VENDORED_IMPORTTIME)
        chains = import_chains(rows)
        # rich.console comes from another (vendored) package: its importer chain is reported.
        self.assertEqual(chains["tool._vendor.rich.console"]["chain"], ["tool.utils.logging", "tool.utils", "tool.cli"])
        self.assertEqual(chains["tool._vendor.rich.console"]["cumulative_us"], 9000)
        self.assertEqual(chains["asyncio"]["chain"],
                         ["tool._vendor.rich.console", "tool.utils.logging", "tool.utils", "tool.cli"])
        # Same-package and depth-0 imports are not crossings.
        self.assertNotIn("tool.utils.logging", chains)
        self.assertNotIn("tool.cli", chains)
        self.assertNotIn("tool._vendor.rich.text", chains)

    def test_render_cross_package_imports(self):
        report = {"command": ["tool"], "repeat": 1, "wall_ms_median": 20.0, "instrumented_wall_ms_median": 21.0,
                  "python": {"import_ms_median": 10.0, "modules_imported_median": 6,
                             "top_level_imports_by_cumulative_ms": [], "packages_by_self_ms": [],
                             "cross_package_imports": [{"module": "asyncio", "cumulative_ms": 3.0,
                                                        "imported_by": ["a", "b", "c", "d", "e", "f"]}]},
                  "notes": []}
        text = render_startup(report)
        self.assertIn("who pulls them in", text)
        self.assertIn("| `asyncio` | 3.0 | `a` ← `b` ← `c` ← `d` ← … (2 more) |", text)

    def test_package_key(self):
        self.assertEqual(_package_key("pip._vendor.rich.console"), "pip._vendor.rich")
        self.assertEqual(_package_key("pip._internal.cli"), "pip")
        self.assertEqual(_package_key("asyncio"), "asyncio")

class StartupRunTests(unittest.TestCase):
    def test_python_command(self):
        report = analyze_startup([sys.executable, "-c", "import json"], repeat=2)
        self.assertEqual(report["exit_codes"], [0])
        modules = [row["module"] for row in report["python"]["top_level_imports_by_cumulative_ms"]]
        self.assertIn("json", modules)
        self.assertGreater(report["python"]["interpreter_floor_ms_median"], 0)
        self.assertIsInstance(report["python"]["cross_package_imports"], list)
        self.assertIn("# Startup analysis", render_startup(report))
        self.assertNotIn("PYTHONPROFILEIMPORTTIME", os.environ)

    def test_interpreter_startup_is_not_charged_to_the_program(self):
        report = analyze_startup([sys.executable, "-S", "-c", "pass"], repeat=1)
        self.assertEqual(report["python"]["import_ms_median"], 0.0)
        self.assertEqual(report["python"]["interpreter_flags"], ["-S"])
        self.assertFalse(any("imports take" in note for note in report["notes"]))

    def test_stdin_must_be_a_regular_file(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "in.txt"
            target.write_text("x")
            link = Path(td) / "link"
            os.symlink(target, link)
            with self.assertRaises(ValueError):
                analyze_startup(["cat"], repeat=1, stdin_path=link)
            fifo = Path(td) / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                analyze_startup(["cat"], repeat=1, stdin_path=fifo)
            self.assertEqual(analyze_startup(["cat"], repeat=1, stdin_path=target)["exit_codes"], [0])

    def test_failing_command_is_noted(self):
        report = analyze_startup([sys.executable, "-c", "raise SystemExit(3)"], repeat=1)
        self.assertEqual(report["exit_codes"], [3])
        self.assertTrue(any("exited with" in note for note in report["notes"]))


if __name__ == "__main__":
    unittest.main()
