import importlib.util
import errno
import http.client
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import socket
import subprocess
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from email.message import Message
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "benchmarks" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load_script("run_llm_optimize")
demo = load_script("demo_lz4r_xray")


def response(content="candidate"):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


def http_error(status, retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://example.invalid/chat/completions", status, "failure", headers, io.BytesIO())


def report(accepted=False):
    measurement = SimpleNamespace(ok=True, fixed_work=True, verdict="VERIFIED_FASTER", pmu_ok=True,
                                  residency_known=True, min_pcore_share=0.95, noise_cv_pct=1.0,
                                  quiet_for_timing=True, cycle_reduction_ratio=1.2, rounds=6,
                                  controls=[{}, {}], hardware_gate={"passed": True}) if accepted else None
    return SimpleNamespace(abba_result=measurement, parity_passed=accepted, winning_label="candidate",
                           winning_code="new\n" if accepted else "", compiling_variants_count=1,
                           parsed_variants_count=1, turn2_prompt="revise", application_snapshot={},
                           to_dict=lambda: {"winning_code": "new\n" if accepted else "", "parity_passed": accepted})


class TestChatFailures(unittest.TestCase):
    def call(self):
        return driver.call_chat_completions([], model="test", api_base="https://example.invalid/v1", api_key="test")

    def test_retryable_http_statuses_recover_with_bounded_retry_after(self):
        for status in (429, 500, 502, 503, 504):
            with self.subTest(status=status), patch.object(driver.urllib.request, "urlopen", side_effect=[
                http_error(status, "999999"), response(),
            ]) as request, patch.object(driver.time, "sleep") as sleep:
                self.assertEqual(self.call(), "candidate")
                self.assertEqual(request.call_count, 2)
                sleep.assert_called_once_with(30.0)

    def test_retry_budget_exhaustion_is_explicit(self):
        with patch.object(driver.urllib.request, "urlopen", side_effect=[http_error(429) for _ in range(3)]) as request, patch.object(driver.time, "sleep") as sleep:
            with self.assertRaisesRegex(driver.ChatCompletionError, "HTTP 429 after 3"):
                self.call()
            self.assertEqual(request.call_count, 3)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.0, 2.0])

    def test_nonretryable_status_and_permanent_transport_failure_do_not_retry(self):
        for failure in (http_error(400), http_error(401), http_error(501),
                        urllib.error.URLError("unknown URL type"),
                        urllib.error.URLError(PermissionError(errno.EACCES, "denied")),
                        urllib.error.URLError(socket.gaierror(socket.EAI_NONAME, "unknown host"))):
            with self.subTest(failure=str(failure)), patch.object(driver.urllib.request, "urlopen", side_effect=failure) as request, patch.object(driver.time, "sleep") as sleep:
                with self.assertRaises(driver.ChatCompletionError):
                    self.call()
                self.assertEqual(request.call_count, 1)
                sleep.assert_not_called()

    def test_transient_transport_errors_recover(self):
        failures = (
            urllib.error.URLError(ConnectionRefusedError(errno.ECONNREFUSED, "refused")),
            urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")),
            ConnectionResetError(errno.ECONNRESET, "reset"), TimeoutError("timed out"),
            http.client.RemoteDisconnected("closed"), http.client.IncompleteRead(b"partial", 10),
        )
        for failure in failures:
            with self.subTest(failure=str(failure)), patch.object(driver.urllib.request, "urlopen", side_effect=[failure, response()]) as request, patch.object(driver.time, "sleep") as sleep:
                self.assertEqual(self.call(), "candidate")
                self.assertEqual(request.call_count, 2)
                sleep.assert_called_once_with(1.0)

    def test_transport_and_status_errors_share_one_retry_budget(self):
        with patch.object(driver.urllib.request, "urlopen", side_effect=[
            http_error(503), urllib.error.URLError(TimeoutError("timed out")),
            ConnectionResetError(errno.ECONNRESET, "reset"),
        ]) as request, patch.object(driver.time, "sleep") as sleep:
            with self.assertRaisesRegex(driver.ChatCompletionError, "after 3 attempt"):
                self.call()
            self.assertEqual(request.call_count, 3)
            self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.0, 2.0])

    def test_retry_after_dates_and_invalid_headers_remain_bounded(self):
        for value, expected in (("Thu, 01 Jan 1970 00:00:05 GMT", 5.0), ("-3", 0.0),
                                ("not-a-date", 2.0), ("inf", 30.0)):
            with self.subTest(value=value), patch.object(driver.time, "time", return_value=0), patch.object(driver.time, "sleep") as sleep, patch.object(driver.urllib.request, "urlopen", side_effect=[
                http_error(503, "0"), http_error(503, value), response(),
            ]):
                self.assertEqual(self.call(), "candidate")
                self.assertEqual(sleep.call_args_list[-1].args[0], expected)

    def test_malformed_and_missing_assistant_content_never_becomes_blank_reply(self):
        bodies = [b"not json", b"\xff", b"null", b"[]", b"{}", b'{"choices": []}',
                  b'{"choices": [null]}', b'{"choices": [{"message": null}]}',
                  b'{"choices": [{"message": {"content": null}}]}',
                  b'{"choices": [{"message": {"content": []}}]}',
                  b'{"choices": [{"message": {"content": "  "}}]}']
        for body in bodies:
            with self.subTest(body=body), patch.object(driver.urllib.request, "urlopen", return_value=io.BytesIO(body)) as request, patch.object(driver.time, "sleep") as sleep:
                with self.assertRaises(driver.ChatCompletionError):
                    self.call()
                self.assertEqual(request.call_count, 1)
                sleep.assert_not_called()

    def test_provider_and_timing_are_required_before_sharing_source(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "explicitly"):
                driver._resolve_api_credentials("", "")
        argv = ["driver", "example.c", "--function", "target", "--project-root", ".", "--test-cmd", "make test"]
        with patch.object(sys, "argv", argv), patch.object(driver, "call_chat_completions") as send, redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(driver.main(), 2)
            self.assertIn("--build-cmd", stderr.getvalue())
            send.assert_not_called()

    def test_explicit_key_environment_selects_its_provider_default(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai"}, clear=True):
            self.assertEqual(driver._resolve_api_credentials("", "OPENAI_API_KEY"),
                             ("https://api.openai.com/v1", "openai"))
            with self.assertRaisesRegex(ValueError, "environment variable is empty"):
                driver._resolve_api_credentials("", "MISSING")

    def test_explicit_endpoint_never_receives_another_providers_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "openai", "OPENROUTER_API_KEY": "router"}, clear=True):
            self.assertEqual(driver._resolve_api_credentials("https://openrouter.ai/api/v1", ""),
                             ("https://openrouter.ai/api/v1", "router"))
            self.assertEqual(driver._resolve_api_credentials("https://custom.invalid/v1", "")[1], "local")

    def test_authentication_is_not_forwarded_to_a_redirect_origin(self):
        def open_request(request, **kwargs):
            self.assertEqual(request.get_header("Authorization"), "Bearer test")
            redirected = driver.urllib.request.HTTPRedirectHandler().redirect_request(
                request, None, 302, "redirect", {}, "https://another.invalid/chat")
            self.assertIsNone(redirected.get_header("Authorization"))
            return response()
        with patch.object(driver.urllib.request, "urlopen", side_effect=open_request):
            self.assertEqual(self.call(), "candidate")


class TestHeadlessReceipts(unittest.TestCase):
    def setup_driver(self, stack, source, *options):
        stack.enter_context(patch.object(sys, "argv", ["driver", str(source), "--function", "f", "--cpus", "m2_max", "--baseline-file", str(source),
                                                       "--api-base", "http://localhost:8080", *options]))
        stack.enter_context(patch.object(driver, "build_llm_optimization_prompt", return_value="prompt"))
        stack.enter_context(patch.object(driver, "extract_optimization_chunk", return_value=SimpleNamespace(
            file_path=str(source), start_line=1, end_line=1, language="rust")))
        stdout = stack.enter_context(redirect_stdout(io.StringIO()))
        stderr = stack.enter_context(redirect_stderr(io.StringIO()))
        return stdout, stderr

    def test_later_network_failure_keeps_prior_rejected_report_without_applying(self):
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            source = Path(td) / "lib.rs"
            source.write_text("old\n")
            receipt_path = Path(td) / "receipt.json"
            _, stderr = self.setup_driver(stack, source, "--apply-winner", "--out-json", str(receipt_path))
            stack.enter_context(patch.object(driver, "call_chat_completions", side_effect=["first candidate", driver.ChatCompletionError("HTTP 429 exhausted")]))
            evaluate = stack.enter_context(patch.object(driver, "evaluate_and_sweep_llm_response", return_value=report()))
            self.assertEqual(driver.main(), 2)
            receipt = json.loads(receipt_path.read_text())
            self.assertEqual(receipt["turns"][0]["raw_reply"], "first candidate")
            self.assertFalse(receipt["turns"][0]["evaluation"]["parity_passed"])
            self.assertIn("429", receipt["turns"][1]["error"])
            self.assertIsNone(receipt["best_winner"])
            self.assertFalse(receipt["applied"])
            self.assertEqual(source.read_text(), "old\n")
            self.assertEqual(evaluate.call_count, 1)
            self.assertIn("Error:", stderr.getvalue())

    def test_later_evaluation_failure_preserves_history_and_raw_reply(self):
        failures = (OSError("missing input"), ValueError("invalid candidate"), RuntimeError("compiler failed"),
                    subprocess.TimeoutExpired("compiler", 1))
        for failure in failures:
            with self.subTest(failure=str(failure)), tempfile.TemporaryDirectory() as td, ExitStack() as stack:
                source = Path(td) / "lib.rs"
                source.write_text("old\n")
                stdout, _ = self.setup_driver(stack, source, "--apply-winner")
                stack.enter_context(patch.object(driver, "call_chat_completions", side_effect=["first candidate", "second candidate"]))
                stack.enter_context(patch.object(driver, "evaluate_and_sweep_llm_response", side_effect=[report(), failure]))
                self.assertEqual(driver.main(), 2)
                receipt = json.loads(stdout.getvalue())
                self.assertFalse(receipt["turns"][0]["evaluation"]["parity_passed"])
                self.assertEqual(receipt["turns"][1]["raw_reply"], "second candidate")
                self.assertIn("Candidate evaluation failed", receipt["turns"][1]["error"])
                self.assertIsNone(receipt["best_winner"])
                self.assertFalse(receipt["applied"])
                self.assertEqual(source.read_text(), "old\n")

    def test_first_network_failure_still_emits_receipt(self):
        with ExitStack() as stack:
            stdout, _ = self.setup_driver(stack, "unused.rs")
            stack.enter_context(patch.object(driver, "call_chat_completions", side_effect=driver.ChatCompletionError("connection refused")))
            evaluate = stack.enter_context(patch.object(driver, "evaluate_and_sweep_llm_response"))
            self.assertEqual(driver.main(), 2)
            receipt = json.loads(stdout.getvalue())
            self.assertEqual(receipt["error"], "connection refused")
            self.assertIsNone(receipt["best_winner"])
            evaluate.assert_not_called()

    def test_accepted_candidate_stops_before_any_later_network_call(self):
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            source = Path(td) / "lib.rs"
            source.write_text("old\n")
            stdout, _ = self.setup_driver(stack, source, "--apply-winner", "--turns", "3")
            request = stack.enter_context(patch.object(driver, "call_chat_completions", return_value="candidate"))
            stack.enter_context(patch.object(driver, "evaluate_and_sweep_llm_response", return_value=report(True)))
            self.assertEqual(driver.main(), 0)
            self.assertEqual(source.read_text(), "new\n")
            self.assertEqual(request.call_count, 1)
            receipt = json.loads(stdout.getvalue())
            self.assertTrue(receipt["best_winner"]["parity_passed"])
            self.assertTrue(receipt["applied"])

    def test_intervening_source_edit_is_preserved_and_accepted_report_survives(self):
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            source = Path(td) / "lib.rs"
            source.write_text("old\n")
            stdout, _ = self.setup_driver(stack, source, "--apply-winner")
            stack.enter_context(patch.object(driver, "call_chat_completions", return_value="candidate"))

            def evaluate(*args, **kwargs):
                source.write_text("user edit\n")
                return report(True)

            stack.enter_context(patch.object(driver, "evaluate_and_sweep_llm_response", side_effect=evaluate))
            self.assertEqual(driver.main(), 2)
            self.assertEqual(source.read_text(), "user edit\n")
            receipt = json.loads(stdout.getvalue())
            self.assertEqual(receipt["best_winner"]["winning_code"], "new\n")
            self.assertIn("application failed", receipt["error"])
            self.assertFalse(receipt["applied"])

    def test_invalid_cpu_list_and_working_set_fail_before_network(self):
        for options in (("--cpus", ""), ("--cpus", " , "), ("--cpus", "imaginary-cpu"),
                        ("--working-set-kb", "0"), ("--working-set-kb", "nan"),
                        ("--working-set-kb", "inf"), ("--output-capacity", "-1")):
            with self.subTest(options=options), ExitStack() as stack:
                _, stderr = self.setup_driver(stack, "unused.rs", *options)
                request = stack.enter_context(patch.object(driver, "call_chat_completions"))
                self.assertEqual(driver.main(), 2)
                self.assertIn("Error:", stderr.getvalue())
                request.assert_not_called()


class TestDemoReceipts(unittest.TestCase):
    def test_missing_checkout_has_explicit_receipt_outside_tracked_tree(self):
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            destination = Path(td) / "new-receipt"
            destination.mkdir()
            stack.enter_context(patch.object(demo.tempfile, "mkdtemp", return_value=str(destination)))
            stack.enter_context(patch.object(sys, "argv", ["demo", "--lz4r-dir", str(Path(td) / "missing")]))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stderr = stack.enter_context(redirect_stderr(io.StringIO()))
            host = stack.enter_context(patch.object(demo, "query_host_status"))
            discover = stack.enter_context(patch.object(demo, "discover_hotspots_live"))
            self.assertEqual(demo.main(), 2)
            receipt = json.loads((destination / "receipt.json").read_text())
            self.assertFalse(receipt["live_discovery"]["available"])
            self.assertIn("missing workload", receipt["live_discovery"]["reason"])
            self.assertEqual(receipt["target_analyses"], {})
            self.assertIn("Warning:", stderr.getvalue())
            host.assert_not_called()
            discover.assert_not_called()

    def _check_observed_targets(self, extraction_error=None, analysis_error=None):
        from cpu_xray.hotspot import HotspotEntry, HotspotReport
        with tempfile.TemporaryDirectory() as td, ExitStack() as stack:
            root = Path(td)
            core = root / "crates" / "lz4r-core" / "src"
            core.mkdir(parents=True)
            for path in (root / "target" / "release" / "lz4r-bench", root / "testdata" / "silesia" / "dickens"):
                path.parent.mkdir(parents=True)
                path.touch()
            out = root / "chosen.json"
            stack.enter_context(patch.object(sys, "argv", ["demo", "--lz4r-dir", str(root), "--out-json", str(out)]))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(demo, "query_host_status", return_value={}))
            stack.enter_context(patch.object(demo, "run_memory_hierarchy_probe", return_value={}))
            stack.enter_context(patch.object(demo, "discover_static_candidates", return_value=HotspotReport("static_scan", 0, "static_score")))
            entries = [HotspotEntry(1, name, "lz4r_core::" + name, name, "bench", 80, 80, 8, 8, "main")
                       for name in ("actual_compress", "actual_decode")]
            stack.enter_context(patch.object(demo, "discover_hotspots_live", side_effect=[
                HotspotReport("live_sample", 10, "samples", hotspots=[entry]) for entry in entries]))

            def extract(source, function):
                return SimpleNamespace(target_function=function, file_path=str(core / "lib.rs"),
                                       start_line=1, end_line=2, forbid_unsafe=False, msrv="1.70",
                                       table_footprints={}, inlined_helpers=[], assembled_prompt_chunk="code")

            stack.enter_context(patch.object(demo, "extract_optimization_chunk", side_effect=extraction_error or extract))
            stack.enter_context(patch.object(demo, "analyze_source_function", side_effect=analysis_error))
            stack.enter_context(patch.object(demo, "evaluate_cpu_cost", return_value=SimpleNamespace(to_dict=lambda: {})))
            dossier = stack.enter_context(patch.object(demo, "render_synthesis_dossier", return_value="dossier"))
            stack.enter_context(patch.object(demo, "render_turn1_guardrails", return_value="guardrails"))
            failure = extraction_error or analysis_error
            self.assertEqual(demo.main(), 2 if failure else 0)
            receipt = json.loads(out.read_text())
            analyses = receipt["target_analyses"]
            if failure:
                stage = "Source extraction" if extraction_error else "Compiler analysis"
                self.assertIn(stage + " unavailable", receipt["warnings"][0])
                for key, name in (("hc_hotspot", "actual_compress"), ("decode_hotspot", "actual_decode")):
                    self.assertFalse(analyses[key]["available"])
                    self.assertIn(str(failure), analyses[key]["error"])
                    self.assertEqual(analyses[key]["discovery_evidence"]["demangled"], "lz4r_core::" + name)
                self.assertEqual(receipt["live_compress_hc9"]["hotspots"][0]["bare_name"], "actual_compress")
                return
            self.assertEqual(set(analyses), {"hc_hotspot", "decode_hotspot"})
            for key, name in (("hc_hotspot", "actual_compress"), ("decode_hotspot", "actual_decode")):
                self.assertEqual(analyses[key]["chunk_meta"]["target_function"], name)
                self.assertEqual(analyses[key]["discovery_evidence"]["demangled"], "lz4r_core::" + name)
            self.assertTrue(all(call.args[1] == f"{core / 'lib.rs'}:1" for call in dossier.call_args_list))

    def test_targets_come_from_observed_hotspots_not_named_demo_functions(self):
        self._check_observed_targets()

    def test_unavailable_observed_source_keeps_discovery_receipt(self):
        for failure in (OSError("source missing"), ValueError("symbol absent"),
                        RuntimeError("preprocessing failed"), subprocess.TimeoutExpired("compiler", 1)):
            with self.subTest(failure=str(failure)):
                self._check_observed_targets(failure)

    def test_compiler_failure_keeps_observed_discovery_receipt(self):
        self._check_observed_targets(analysis_error=subprocess.TimeoutExpired("compiler", 1))
