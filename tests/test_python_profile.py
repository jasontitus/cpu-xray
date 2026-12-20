"""Consumer-visible attribution and target-command semantics, without dependencies."""
import copy
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import venv
from unittest.mock import patch

from cpu_xray.python_profile import _report, discover_python_profile


def row(name, exclusive, inclusive=None, **kwargs):
    result = {"file": str(Path(__file__).resolve()), "line": 1, "name": name,
              "primitive_calls": 1, "total_calls": 1,
              "exclusive_s": exclusive, "inclusive_s": exclusive if inclusive is None else inclusive,
              "callers": []}
    result.update(kwargs)
    return result


def payload(*rows):
    return {"version": 1, "timer": "time.thread_time", "rows": list(rows),
            "provenance": {"interpreter": sys.executable, "python_version": "3.11.0",
                           "implementation": "cpython", "backend": "cProfile", "requested_argv": [sys.executable, "-c", "pass"],
                           "requested_cwd": str(Path.cwd()), "cwd": str(Path.cwd())}}


class TestPythonProfileParsing(unittest.TestCase):
    def test_denominator_and_callers_survive_top_k(self):
        caller = row("parent", .001, .003)
        caller.pop("callers")
        data = payload(row("hot", .003, .004, primitive_calls=2, total_calls=5, callers=[caller]),
                       row("cold", .001))
        report = _report(data, sys.executable, 1)
        self.assertEqual(report.mode, "python_profile")
        self.assertEqual(report.weight_unit, "instrumented main-thread CPU ms")
        self.assertEqual(report.total_weight, 4)
        entry = report.hotspots[0]
        self.assertEqual(entry.exclusive_pct, 75)
        self.assertEqual(entry.inclusive_pct, 100)
        self.assertEqual((entry.primitive_calls, entry.total_calls), (2, 5))
        self.assertEqual(entry.top_caller, caller["file"] + ":1:parent")
        self.assertEqual(entry.callers[0]["inclusive_cpu_ms"], 3)
        self.assertEqual(report.to_dict()["hotspots"][0]["callers"], entry.callers)
        self.assertIsNone(report.sampled_code)
        self.assertIsNone(report.exec_counters)
        self.assertIsNone(entry.amdahl_speedup_if_2_0x)
        self.assertIsNone(entry.amdahl_speedup_if_1_5x)
        self.assertIsNone(entry.amdahl_max_ceiling)

    def test_malformed_rows_and_callers_are_rejected(self):
        for key, values in {
            "exclusive_s": [-1, float("nan"), float("inf"), "1", True, 1e308],
            "inclusive_s": [-1, float("nan"), float("inf"), 0],
            "total_calls": [-1, 0, 1.5, True, 10 ** 400],
            "primitive_calls": [2, -1, float("nan")],
            "line": [-1, 1.2, True], "file": [None, ""],
            "name": [None, ""], "callers": [None, {}, [None]],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    bad = row("bad", .1)
                    bad[key] = value
                    with self.assertRaises(ValueError):
                        _report(payload(bad), sys.executable, 1)
                    if key != "callers":
                        bad.pop("callers")
                        with self.assertRaises(ValueError):
                            _report(payload(row("callee", .1, callers=[bad])), sys.executable, 1)

    def test_payload_schema_and_duplicates_are_rejected(self):
        for data in (None, [], {}, {"version": True, "timer": "time.thread_time", "rows": []},
                     {"version": 1, "timer": "wall", "rows": []}, payload(None),
                     payload(row("same", 1), row("same", 1))):
            with self.subTest(data=data), self.assertRaises(ValueError):
                _report(data, sys.executable, 1)
        caller = row("parent", 1)
        caller.pop("callers")
        with self.assertRaises(ValueError):
            _report(payload(row("callee", 1, callers=[caller, copy.copy(caller)])), sys.executable, 1)

    def test_zero_denominator_is_finite(self):
        report = _report(payload(row("empty", 0)), sys.executable, 1)
        self.assertEqual(report.hotspots[0].exclusive_pct, 0)
        json.dumps(report.to_dict(), allow_nan=False)

    def test_inconsistent_totals_and_derived_overflow_fail_closed(self):
        for exclusive, inclusive in ((1e-310, 1.0), (0, 1e-310), (1, 2)):
            with self.subTest(exclusive=exclusive), self.assertRaises(ValueError):
                _report(payload(row("bad", exclusive, inclusive)), sys.executable, 1)
        report = _report(payload(row("subnormal", 1e-310)), sys.executable, 1)
        self.assertEqual(report.hotspots[0].inclusive_pct, 100)
        json.dumps(report.to_dict(), allow_nan=False)

    def test_counts_only_callers_do_not_invent_timing(self):
        caller = row("parent", None, primitive_calls=None, total_calls=4)
        caller.pop("callers")
        data = payload(row("callee", .1, callers=[caller]))
        data["provenance"]["backend"] = "profile"
        report = _report(data, sys.executable, 1)
        edge = report.hotspots[0].callers[0]
        self.assertEqual(edge["total_calls"], 4)
        for field in ("primitive_calls", "exclusive_cpu_ms", "inclusive_cpu_ms"):
            self.assertIsNone(edge[field])
        caller["exclusive_s"] = 0.0
        with self.assertRaises(ValueError):
            _report(data, sys.executable, 1)

    def test_malformed_provenance_is_rejected(self):
        for name, values in {
            "interpreter": ["python", "", None],
            "python_version": ["3.8.0", "3.12", "3.12.0", "3.13.0", "3.14.0", "invalid", None],
            "implementation": ["", "not python", None],
            "requested_argv": [[], None, [123], [sys.executable, None], ["other", "-c", "pass"]],
            "requested_cwd": ["relative", None], "cwd": ["relative", None],
            "backend": ["unknown", None],
        }.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    data = payload(row("test", .1))
                    data["provenance"][name] = value
                    with self.assertRaises(ValueError):
                        _report(data, sys.executable, 1)


class TestPythonProfileExecution(unittest.TestCase):
    def profile(self, args, **kwargs):
        return discover_python_profile([sys.executable] + args, **kwargs)

    def test_script_argv_cwd_source_and_local_import(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            script = root / "entry.py"
            (root / "helper.py").write_text("def recurse(n):\n    return recurse(n-1) + 1 if n else 0\n")
            script.write_text(
                "import sys, os, json, __main__\nfrom helper import recurse\n"
                "assert __main__.__dict__ is globals()\nassert recurse(4) == 4\n"
                "with open('result.json', 'w') as out:\n"
                "    json.dump([sys.argv, sys.path[0], os.getcwd(), __file__, __name__], out)\n")
            report = self.profile(["entry.py", "--flag", "argument"], cwd=root, top_k=1000)
            result = json.loads((root / "result.json").read_text())
            self.assertEqual(result, [["entry.py", "--flag", "argument"], str(root), str(root), str(script), "__main__"])
            entry = next(h for h in report.hotspots if h.bare_name == "recurse")
            self.assertEqual(entry.symbol, str(root / "helper.py") + ":1:recurse")
            self.assertEqual(entry.source_location, str(root / "helper.py") + ":1")
            self.assertEqual((entry.primitive_calls, entry.total_calls), (1, 5))
            self.assertTrue(any(c["function"] == entry.symbol and c["total_calls"] == 4 for c in entry.callers))
            self.assertTrue(any(c["function"] == str(script) + ":1:<module>" for c in entry.callers))

    def test_module_package_relative_import_and_argv(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            package = root / "workpkg"
            package.mkdir()
            (package / "__init__.py").write_text("import sys\nif sys.argv[0] != '-m': raise RuntimeError('incorrect module lookup argv')\n")
            (package / "helper.py").write_text("def answer():\n    return 42\n")
            main = package / "__main__.py"
            main.write_text(
                "import sys, json, __main__\nfrom .helper import answer\n"
                "assert answer() == 42\nassert __main__.__dict__ is globals()\n"
                "with open('result.json', 'w') as out:\n"
                "    json.dump([sys.argv, sys.path[0], __package__, __spec__.name], out)\n")
            report = self.profile(["-m", "workpkg", "arg"], cwd=root, top_k=1000)
            self.assertEqual(json.loads((root / "result.json").read_text()),
                             [[str(main), "arg"], str(root), "workpkg", "workpkg.__main__"])
            self.assertTrue(any(h.symbol == str(package / "helper.py") + ":1:answer" for h in report.hotspots))

    def test_code_argv_path_and_main_namespace(self):
        with TemporaryDirectory() as temporary:
            code = ("import sys, json, __main__; assert '__file__' not in globals(); "
                    "assert __main__.__dict__ is globals(); "
                    "json.dump([sys.argv, sys.path[0]], open('result.json', 'w'))")
            report = self.profile(["-c", code, "one", "-O"], cwd=temporary, top_k=1000)
            self.assertEqual(json.loads((Path(temporary) / "result.json").read_text()), [["-c", "one", "-O"], ""])
            self.assertTrue(any(h.symbol == "<string>:1:<module>" and h.source_location is None for h in report.hotspots))

    def test_flags_preserve_target_semantics(self):
        code = ("import sys\n"
                "if not (sys.flags.optimize == 2 and sys.flags.no_site and "
                "sys.flags.dont_write_bytecode and sys.flags.ignore_environment and "
                "sys.flags.no_user_site and sys._xoptions['utf8'] == '1' and 'error' in sys.warnoptions):\n"
                "    raise RuntimeError('interpreter flags were not preserved')\n")
        self.profile(["-OO", "-S", "-B", "-E", "-s", "-u", "-Werror", "-X", "utf8=1", "-c", code])
        self.profile(["-I", "-c", "import sys; assert sys.flags.isolated; assert '' not in sys.path"])
        self.profile(["--check-hash-based-pycs", "always", "-c", "pass"])
        if sys.version_info >= (3, 11):
            self.profile(["-P", "-c", "import sys; assert sys.flags.safe_path; assert '' not in sys.path"])

    def test_target_deprecation_still_fails_under_werror(self):
        code = "import warnings; warnings.warn('The profile module is deprecated by target', DeprecationWarning)"
        with self.assertRaisesRegex(RuntimeError, "DeprecationWarning: The profile module is deprecated by target"):
            self.profile(["-Werror", "-c", code])

    def test_environment_and_safe_path_flags(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            extra = root / "injected"
            extra.mkdir()
            with patch.dict(os.environ, {"PYTHONPATH": str(extra)}):
                self.profile(["-E", "-c", "import sys; assert {!r} not in sys.path".format(str(extra))], cwd=root)
                self.profile(["-S", "-c", "import sys; assert 'site' not in sys.modules"], cwd=root)
                self.profile(["-I", "-c", "import sys; assert {!r} not in sys.path; assert {!r} not in sys.path".format(
                    str(root), str(extra))], cwd=root)
                if sys.version_info >= (3, 11):
                    self.profile(["-P", "-c", "import sys; assert {!r} not in sys.path; assert {!r} in sys.path".format(
                        str(root), str(extra))], cwd=root)

    def test_target_virtual_environment_is_preserved(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            environment = root / ".venv"
            venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(environment)
            interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            script = root / "entry.py"
            script.write_text("import json, sys, os\njson.dump([sys.executable, sys.prefix, sys.argv, os.getcwd()], open('result.json', 'w'))\n")
            report = discover_python_profile([str(interpreter), "entry.py", "arg"], cwd=root)
            self.assertEqual(json.loads((root / "result.json").read_text()),
                             [str(interpreter), str(environment), ["entry.py", "arg"], str(root)])
            provenance = report.to_dict()["profiling_provenance"]
            self.assertEqual(provenance["interpreter"], str(interpreter))
            self.assertEqual(provenance["requested_argv"], [str(interpreter), "entry.py", "arg"])
            self.assertEqual(provenance["requested_cwd"], str(root))
            self.assertEqual(provenance["cwd"], str(root))
            self.assertEqual(provenance["python_version"], ".".join(map(str, sys.version_info[:3])))
            self.assertEqual(provenance["implementation"], sys.implementation.name)

    def test_shutdown_callbacks_keep_main_namespace_and_argv_but_are_unprofiled(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            code = ("import atexit, json, sys\n"
                    "def shutdown_callback():\n"
                    "    import __main__\n"
                    "    with open('shutdown.json', 'w') as out:\n"
                    "        json.dump([__main__.__dict__ is globals(), sys.argv], out)\n"
                    "atexit.register(shutdown_callback)\n")
            script = root / "entry.py"
            script.write_text(code)
            for args, argv in ((["entry.py", "arg"], ["entry.py", "arg"]),
                               (["-m", "entry", "arg"], [str(script), "arg"]),
                               (["-c", code, "arg"], ["-c", "arg"])):
                with self.subTest(args=args):
                    report = self.profile(args, cwd=root, top_k=1000)
                    self.assertEqual(json.loads((root / "shutdown.json").read_text()), [True, argv])
                    self.assertFalse(any(h.bare_name == "shutdown_callback" for h in report.hotspots))
                    self.assertTrue(any(w.startswith("SHUTDOWN_SCOPE:") for w in report.warnings))

    def test_worker_thread_is_excluded_from_function_attribution(self):
        with TemporaryDirectory() as temporary:
            code = ("import threading, pathlib\n"
                    "def worker_only():\n"
                    "    pathlib.Path('worker-ran').write_text(str(sum(range(1000))))\n"
                    "def main_only():\n"
                    "    thread = threading.Thread(target=worker_only)\n"
                    "    thread.start()\n"
                    "    thread.join()\n"
                    "main_only()\n")
            report = self.profile(["-c", code], cwd=temporary, top_k=10000)
            self.assertEqual((Path(temporary) / "worker-ran").read_text(), str(sum(range(1000))))
            self.assertFalse(any(h.bare_name == "worker_only" for h in report.hotspots))
            self.assertTrue(any(h.bare_name == "main_only" for h in report.hotspots))
            expected = "cProfile" if sys.implementation.name == "cpython" and sys.version_info < (3, 12) else "profile"
            self.assertEqual(report.profiling_provenance["backend"], expected)
            json.dumps(report.to_dict(), allow_nan=False)

    def test_distinct_code_objects_with_one_identity_retain_all_calls(self):
        code = ("source = 'def generated():\\n    return next_function() if next_function else sum(range(10))\\n'\n"
                "leaf = {'next_function': None}\n"
                "exec(compile(source, 'dynamic.py', 'exec'), leaf)\n"
                "outer = {'next_function': leaf['generated']}\n"
                "exec(compile(source, 'dynamic.py', 'exec'), outer)\n"
                "outer['generated']()\n")
        report = self.profile(["-c", code], top_k=1000)
        entry = next(h for h in report.hotspots if h.bare_name == "generated")
        self.assertEqual(entry.total_calls, 2)
        self.assertTrue(any(c["function"] == entry.symbol and c["total_calls"] == 1 for c in entry.callers))
        self.assertTrue(any(w.startswith("FUNCTION_IDENTITY_SCOPE:") for w in report.warnings))
        json.dumps(report.to_dict(), allow_nan=False)

    def test_code_dedentation_matches_target_python_version(self):
        code = "    def indented():\n        return 42\n    indented()\n"
        if sys.version_info >= (3, 14):
            report = self.profile(["-c", code], top_k=1000)
            self.assertTrue(any(h.bare_name == "indented" for h in report.hotspots))
        else:
            with self.assertRaisesRegex(RuntimeError, "IndentationError"):
                self.profile(["-c", code])

    def test_relative_dynamic_source_after_chdir_is_not_misattributed(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "nested").mkdir()
            (root / "worker.py").write_text("raise RuntimeError('wrong source file')\n")
            (root / "nested" / "worker.py").write_text("def dynamic_worker():\n    return sum(range(10))\ndynamic_worker()\n")
            code = "import os, runpy; os.chdir('nested'); runpy.run_path('worker.py')"
            report = self.profile(["-c", code], cwd=root, top_k=10000)
            entry = next(h for h in report.hotspots if h.bare_name == "dynamic_worker")
            self.assertEqual(entry.symbol, "worker.py:1:dynamic_worker")
            self.assertIsNone(entry.source_location)
            self.assertTrue(any(w.startswith("RELATIVE_SOURCE_UNRESOLVED:") for w in report.warnings))

    def test_end_of_options_and_source_encoding(self):
        with TemporaryDirectory() as temporary:
            script = Path(temporary) / "-m"
            script.write_bytes(b"# coding: latin-1\nassert '\xe9' == chr(233)\n")
            report = self.profile(["--", "-m"], cwd=temporary, top_k=10000)
            self.assertTrue(any((h.source_location or "").startswith(str(script.resolve()) + ":") for h in report.hotspots))

    def test_exceptions_and_nonzero_exit_are_failures(self):
        for code, message in (("raise ValueError('target broke')", "target broke"),
                              ("raise SystemExit(7)", "code 7"),
                              ("raise SystemExit('target stopped')", "target stopped"),
                              ("raise KeyboardInterrupt", "KeyboardInterrupt"),
                              ("import os; os._exit(4)", "code 4"),
                              ("syntax error !", "SyntaxError")):
            with self.subTest(code=code), self.assertRaisesRegex(RuntimeError, message):
                self.profile(["-c", code])
        for code in ("raise SystemExit", "raise SystemExit(0)"):
            self.assertEqual(self.profile(["-c", code]).mode, "python_profile")

    def test_missing_script_module_interpreter_and_profile_fail(self):
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "exited with code"):
                self.profile(["missing.py"], cwd=temporary)
            with self.assertRaisesRegex(RuntimeError, "No module named"):
                self.profile(["-m", "cpu_xray_nonexistent_test_module"], cwd=temporary)
            with self.assertRaisesRegex(RuntimeError, "Cannot execute"):
                discover_python_profile([str(Path(temporary) / "no-python"), "-c", "pass"])
            with self.assertRaisesRegex(RuntimeError, "Invalid Python profiling output"):
                self.profile(["-c", "import os; os._exit(0)"])

    def test_timeout_is_a_failure(self):
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            self.profile(["-c", "import time; time.sleep(60)"], timeout_s=.1)

    def test_timeout_does_not_wait_for_inherited_output_handles(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            code = ("import subprocess, sys, time, pathlib; "
                    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                    "pathlib.Path('child.pid').write_text(str(child.pid)); time.sleep(60)")
            started = time.monotonic()
            try:
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    self.profile(["-c", code], cwd=root, timeout_s=.5)
                self.assertLess(time.monotonic() - started, 3)
                self.assertTrue((root / "child.pid").is_file())
            finally:
                if (root / "child.pid").is_file():
                    try:
                        os.kill(int((root / "child.pid").read_text()), 9)
                    except ProcessLookupError:
                        pass

    def test_unsupported_inputs_do_not_launch(self):
        with patch("cpu_xray.python_profile.subprocess.Popen") as launch:
            for args in ([], ["-"], ["-i", "-c", "pass"], ["-x", "script.py"],
                         ["-X", "perf", "script.py"], ["-m"], ["-c"], ["-W"],
                         ["--help"], ["script.pyc"], ["app.pyz"], ["-ES", "script.py"]):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    self.profile(args)
            for kwargs in ({"timeout_s": float("nan")}, {"timeout_s": 0}, {"timeout_s": -1},
                           {"timeout_s": True}, {"top_k": 0}, {"top_k": -1}, {"top_k": 1.5}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    self.profile(["-c", "pass"], **kwargs)
            launch.assert_not_called()

    def test_malformed_output_is_a_failure(self):
        def launch(command, **kwargs):
            Path(command[-2]).write_text('{"version": 1, "timer": "time.thread_time", "rows": [null]}')
            return SimpleNamespace(wait=lambda timeout: 0, returncode=0)
        with patch("cpu_xray.python_profile.subprocess.Popen", side_effect=launch):
            with self.assertRaisesRegex(RuntimeError, "Invalid Python profiling output"):
                self.profile(["-c", "pass"])


if __name__ == "__main__":
    unittest.main()
