"""Unit tests for opt-in typed stdout tolerance."""
from __future__ import annotations

import unittest

from cpu_xray.tolerance import compare_stdout, normalize_tolerance


class NormalizeToleranceTests(unittest.TestCase):
    def test_none_is_byte_exact(self):
        self.assertIsNone(normalize_tolerance(None))

    def test_accepts_rtol_atol_ulp(self):
        tol = normalize_tolerance({"stdout": {"atol": 1e-9, "rtol": 1e-5, "max_ulp": 2}})
        self.assertEqual(tol, {"stdout": {"atol": 1e-9, "rtol": 1e-5, "max_ulp": 2}})

    def test_rejects_bad_shapes_and_ranges(self):
        bad = [
            {},
            {"stderr": {}},
            {"stdout": {}},
            {"stdout": {"atol": 0, "rtol": 0}},
            {"stdout": {"rtol": -1}},
            {"stdout": {"atol": float("nan")}},
            {"stdout": {"rtol": 2.0}},
            {"stdout": {"max_ulp": True}},
            {"stdout": {"max_ulp": 17}},
            {"stdout": {"max_ulp": -1}},
            {"stdout": {"extra": 1}},
        ]
        for raw in bad:
            with self.assertRaises(ValueError, msg=repr(raw)):
                normalize_tolerance(raw)


class CompareStdoutTests(unittest.TestCase):
    def tol(self, **spec):
        value = normalize_tolerance({"stdout": spec})
        assert value is not None
        return value

    def test_identical_bytes_pass(self):
        result = compare_stdout(b"a=1.0\nb=2\n", b"a=1.0\nb=2\n", self.tol(rtol=1e-6))
        self.assertTrue(result["ok"])
        self.assertEqual(result["numeric_tokens"], 1)  # only the decimal literal

    def test_integers_stay_exact_even_with_ulp_tolerance(self):
        result = compare_stdout(b"q0 45046 0.8396\n", b"q0 45047 0.8396\n", self.tol(max_ulp=16))
        self.assertFalse(result["ok"])
        self.assertIn("non-numeric", result["detail"])

    def test_embedded_decimal_is_compared(self):
        result = compare_stdout(b"dist=0.5000000\n", b"dist=0.5000001\n", self.tol(rtol=1e-5))
        self.assertTrue(result["ok"])
        self.assertGreater(result["observed_error"]["rel"], 0.0)

    def test_numeric_difference_within_rtol(self):
        result = compare_stdout(b"v=1.000000000\n", b"v=1.000000100\n", self.tol(rtol=1e-5))
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(result["observed_error"]["rel"], 1e-7, places=9)

    def test_numeric_difference_outside_tolerance_fails(self):
        result = compare_stdout(b"v=1.0\n", b"v=1.01\n", self.tol(rtol=1e-5))
        self.assertFalse(result["ok"])
        self.assertIn("line 1", result["detail"])

    def test_non_numeric_token_must_match_exactly(self):
        result = compare_stdout(b"row 1\n", b"Row 1\n", self.tol(rtol=1.0))
        self.assertFalse(result["ok"])
        self.assertIn("non-numeric", result["detail"])

    def test_line_and_token_counts_are_strict(self):
        self.assertFalse(compare_stdout(b"1\n2\n", b"1\n", self.tol(rtol=1.0))["ok"])
        self.assertFalse(compare_stdout(b"1 2\n", b"1  2\n", self.tol(rtol=1.0))["ok"])

    def test_crlf_is_not_whitespace_equivalent(self):
        result = compare_stdout(b"v=1.0\r\n", b"v=1.0\n", self.tol(rtol=1.0))
        self.assertFalse(result["ok"])

    def test_float32_ulp_distance(self):
        base = b"v=1.0\n"
        one_ulp = b"v=1.0000001192092896\n"   # 1 + 2^-23
        two_ulp = b"v=1.0000002384185791\n"   # 1 + 2 * 2^-23
        self.assertTrue(compare_stdout(base, one_ulp, self.tol(max_ulp=1))["ok"])
        self.assertFalse(compare_stdout(base, two_ulp, self.tol(max_ulp=1))["ok"])
        self.assertTrue(compare_stdout(base, two_ulp, self.tol(max_ulp=2))["ok"])

    def test_ulp_is_undefined_for_nan_and_inf(self):
        self.assertFalse(compare_stdout(b"v=1.0\n", b"v=inf\n", self.tol(max_ulp=16))["ok"])
        self.assertFalse(compare_stdout(b"v=nan\n", b"v=nan \n", self.tol(max_ulp=16))["ok"])

    def test_overflowing_literal_is_not_tolerated_as_infinity(self):
        result = compare_stdout(b"v=1.0\n", b"v=1e999999\n", self.tol(rtol=1.0))
        self.assertFalse(result["ok"])
        self.assertIn("non-finite", result["detail"])

    def test_zero_sign_flip_is_not_free(self):
        # +0.0 and -0.0 differ only in sign bit; monotone ordering keeps them 1 ULP apart.
        self.assertFalse(compare_stdout(b"v=0.0\n", b"v=-0.0\n", self.tol(max_ulp=0))["ok"])
        self.assertTrue(compare_stdout(b"v=0.0\n", b"v=-0.0\n", self.tol(max_ulp=1))["ok"])

    def test_atol_only(self):
        self.assertTrue(compare_stdout(b"v=1.0\n", b"v=1.0005\n", self.tol(atol=1e-3))["ok"])
        self.assertFalse(compare_stdout(b"v=1.0\n", b"v=1.002\n", self.tol(atol=1e-3))["ok"])


if __name__ == "__main__":
    unittest.main()
