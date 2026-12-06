"""Consumer-facing review status, evidence preservation and argument failures."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from cpu_xray import cli
from cpu_xray.cpu_profiles import CPU_PROFILES


class SIMDReviewCLITests(unittest.TestCase):
    def arguments(self):
        return [
            "review-simd", "--sampled-profile", "release.json",
            "--source", "src/parser.cpp", "--function", "parser::scan",
            "--workload", "corpus.json",
        ]

    def invoke(self, arguments, report):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("cpu_xray.simd_review.review_simd", return_value=report) as review, \
                patch.object(cli, "resolve_cpu_profile", return_value=CPU_PROFILES["m2_max"]) as resolve, \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = cli.main(arguments)
        return status, stdout.getvalue(), stderr.getvalue(), review, resolve

    def test_required_evidence_arguments_cannot_be_omitted(self):
        for option in ("--sampled-profile", "--source", "--function", "--workload"):
            with self.subTest(option=option):
                arguments = self.arguments()
                index = arguments.index(option)
                del arguments[index:index + 2]
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    cli.main(arguments)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(option, stderr.getvalue())
                self.assertIn("required", stderr.getvalue())

    def test_unknown_workload_interpretations_are_rejected(self):
        for option, value in (("--workload-format", "csv"), ("--workload-domain", "parser-execution")):
            with self.subTest(option=option):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    cli.main(self.arguments() + [option, value])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("invalid choice", stderr.getvalue())
                self.assertIn(value, stderr.getvalue())

    def test_unavailable_artifact_report_keeps_failure_evidence_and_defaults(self):
        report = {
            "available": False,
            "unavailable_reason": "Release executable SHA-256 does not match the sampled profile",
            "mode": "simd_review",
            "provenance": {"sampled_profile": "release.json"},
            "recommendations": [],
            "blockers": ["Release artifact identity could not be verified"],
            "limitations": ["Workload association is caller-attested, not verified runtime correspondence"],
        }
        status, stdout, stderr, review, resolve = self.invoke(self.arguments(), report)
        self.assertEqual(status, 2)
        self.assertEqual(json.loads(stdout), report)
        self.assertEqual(stderr, "")
        resolve.assert_called_once_with("local")
        review.assert_called_once_with(
            "release.json", "parser::scan", "src/parser.cpp", CPU_PROFILES["m2_max"],
            workload_path="corpus.json", workload_format="json", workload_domain="bytes",
        )

    def test_available_review_with_dependency_blockers_is_not_a_speedup_or_cli_failure(self):
        report = {
            "available": True, "unavailable_reason": None, "mode": "simd_review",
            "provenance": {"workload_association": "caller-attested"},
            "recommendations": [],
            "blockers": ["Unsupported dependency semantics; independence remains unproven"],
            "limitations": ["No measured gain; memory aliasing requires independent proof"],
        }
        for domain in ("bytes", "json-strings", "json-structurals"):
            with self.subTest(domain=domain):
                arguments = self.arguments()
                arguments[arguments.index("--workload") + 1] = "observations.json"
                arguments += ["--cpu", "m2_max", "--workload-format", "telemetry", "--workload-domain", domain]
                status, stdout, stderr, review, resolve = self.invoke(arguments, report)
                self.assertEqual(status, 0)
                self.assertEqual(json.loads(stdout), report)
                self.assertEqual(stderr, "")
                resolve.assert_called_once_with("m2_max")
                review.assert_called_once_with(
                    "release.json", "parser::scan", "src/parser.cpp", CPU_PROFILES["m2_max"],
                    workload_path="observations.json", workload_format="telemetry", workload_domain=domain,
                )

    def test_nonfinite_metric_cannot_escape_as_invalid_json(self):
        report = {"available": True, "mode": "simd_review", "workload": {"ascii_fraction": float("nan")}}
        status, stdout, stderr, _, _ = self.invoke(self.arguments(), report)
        self.assertEqual(status, 2)
        self.assertEqual(stdout, "")
        self.assertIn("JSON", stderr)


if __name__ == "__main__":
    unittest.main()
