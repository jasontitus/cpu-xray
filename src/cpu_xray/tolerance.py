"""Opt-in typed numeric tolerance for stdout parity checks.

Byte-exact stdout remains the default. A caller may instead declare a bounded
numeric tolerance for printed numbers:

    {"stdout": {"atol": 0.0, "rtol": 1e-5, "max_ulp": 1}}

Semantics:
  * Only decimal/exponent numeric literals (``1.5``, ``.5``, ``2e-3``) are
    tolerant. Integers (rowids, counts, indices) stay byte-exact, so a
    one-ULP rule cannot silently accept a different row.
  * Every other byte — identifiers, punctuation, separators, line endings —
    must match exactly, in the same order, on the same lines.
  * A numeric pair passes when a positive ``atol``/``rtol`` bound holds
    (``|a - b| <= atol + rtol * |a|``) **or** when ``max_ulp`` is declared and
    the float32 bit-pattern distance is ``<= max_ulp``. A zero ``atol``/``rtol``
    pair does not by itself accept a differing encoding (so ``+0.0`` vs
    ``-0.0`` still needs a ULP allowance).
  * ``max_ulp`` is measured on IEEE-754 binary32 (the SIMD distance-kernel
    domain), not binary64. Values outside the finite float32 range, ``nan``
    and ``inf`` are never treated as numeric.
  * Output-file digests and row/ID ordering are never relaxed by this module.

The result records the maximum observed absolute, relative and ULP error so a
caller can report ``correctness_mode="typed_tolerance"`` with evidence rather
than silently accepting a different encoding.
"""
from __future__ import annotations

import math
import re
import struct
from typing import Any

_FLOAT_TOKEN = re.compile(
    rb"[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)"
)
_MAX_ULP = 16


def normalize_tolerance(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize a tolerance declaration (``None`` means byte-exact)."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"stdout"}:
        raise ValueError("tolerance must contain only 'stdout'")
    spec = raw["stdout"]
    if not isinstance(spec, dict) or not spec:
        raise ValueError("tolerance.stdout must be a non-empty object")
    unknown = set(spec) - {"atol", "rtol", "max_ulp"}
    if unknown:
        raise ValueError("tolerance.stdout has unsupported fields: " + ", ".join(sorted(unknown)))

    atol = spec.get("atol", 0.0)
    rtol = spec.get("rtol", 0.0)
    for name, value in (("atol", atol), ("rtol", rtol)):
        if type(value) not in (int, float) or not math.isfinite(value) or not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"tolerance.stdout.{name} must be a finite number in [0.0, 1.0]")
    raw_ulp = spec.get("max_ulp")
    max_ulp = None
    if raw_ulp is not None:
        if type(raw_ulp) is not int or not (0 <= raw_ulp <= _MAX_ULP):
            raise ValueError(f"tolerance.stdout.max_ulp must be an integer in [0, {_MAX_ULP}]")
        max_ulp = raw_ulp
    if not (float(atol) > 0.0 or float(rtol) > 0.0 or max_ulp is not None):
        raise ValueError("tolerance.stdout must declare atol > 0, rtol > 0, or max_ulp")
    normalized = {"atol": float(atol), "rtol": float(rtol)}
    if max_ulp is not None:
        normalized["max_ulp"] = max_ulp
    return {"stdout": normalized}


def _f32_bits(value: float) -> int | None:
    """Return monotone-ordered float32 bits, or None when ULP is undefined."""
    try:
        packed = struct.pack("<f", value)
    except OverflowError:
        return None
    as_f32 = struct.unpack("<f", packed)[0]
    if not math.isfinite(as_f32):
        return None
    bits = struct.unpack("<I", packed)[0]
    # Map IEEE-754 to a monotone integer so +0/-0 and negative values compare sanely.
    return (~bits & 0xFFFFFFFF) if (bits & 0x80000000) else (bits | 0x80000000)


def compare_stdout(base: bytes, cand: bytes, tolerance: dict[str, Any]) -> dict[str, Any]:
    """Compare two stdout payloads under a normalized tolerance declaration."""
    spec = tolerance["stdout"]
    atol = spec["atol"]
    rtol = spec["rtol"]
    max_ulp = spec.get("max_ulp")

    base_lines = base.split(b"\n")
    cand_lines = cand.split(b"\n")
    if len(base_lines) != len(cand_lines):
        return {
            "ok": False,
            "numeric_tokens": 0,
            "observed_error": None,
            "detail": f"stdout line count differs ({len(base_lines)} vs {len(cand_lines)})",
        }

    numeric_tokens = 0
    max_abs = 0.0
    max_rel = 0.0
    max_ulp_seen = 0
    for line_no, (b_line, c_line) in enumerate(zip(base_lines, cand_lines), start=1):
        b_matches = list(_FLOAT_TOKEN.finditer(b_line))
        c_matches = list(_FLOAT_TOKEN.finditer(c_line))
        if len(b_matches) != len(c_matches):
            return {
                "ok": False,
                "numeric_tokens": numeric_tokens,
                "observed_error": None,
                "detail": (
                    f"numeric token count differs on line {line_no} "
                    f"({len(b_matches)} vs {len(c_matches)})"
                ),
            }
        b_pos = 0
        c_pos = 0
        for b_match, c_match in zip(b_matches, c_matches):
            b_segment = b_line[b_pos:b_match.start()]
            c_segment = c_line[c_pos:c_match.start()]
            if b_segment != c_segment:
                return {
                    "ok": False,
                    "numeric_tokens": numeric_tokens,
                    "observed_error": None,
                    "detail": (
                        f"non-numeric stdout differs at line {line_no}: "
                        f"{b_segment[-24:]!r} vs {c_segment[-24:]!r}"
                    ),
                }
            b_tok = b_match.group()
            c_tok = c_match.group()
            b_pos = b_match.end()
            c_pos = c_match.end()
            numeric_tokens += 1
            if b_tok == c_tok:
                continue
            b_val = float(b_tok)
            c_val = float(c_tok)
            if not (math.isfinite(b_val) and math.isfinite(c_val)):
                return {
                    "ok": False,
                    "numeric_tokens": numeric_tokens,
                    "observed_error": None,
                    "detail": (
                        f"non-finite numeric stdout at line {line_no}: "
                        f"{b_tok!r} vs {c_tok!r}"
                    ),
                }
            abs_err = abs(b_val - c_val)
            rel_err = abs_err / max(abs(b_val), 1e-300)
            max_abs = max(max_abs, abs_err)
            max_rel = max(max_rel, rel_err)
            within_atol_rtol = (atol > 0.0 or rtol > 0.0) and abs_err <= atol + rtol * abs(b_val)
            within_ulp = False
            ulp_err: int | None = None
            if max_ulp is not None:
                b_bits = _f32_bits(b_val)
                c_bits = _f32_bits(c_val)
                if b_bits is not None and c_bits is not None:
                    ulp_err = abs(b_bits - c_bits)
                    max_ulp_seen = max(max_ulp_seen, ulp_err)
                    within_ulp = ulp_err <= max_ulp
            if not (within_atol_rtol or within_ulp):
                detail = (
                    f"numeric stdout differs at line {line_no}: "
                    f"{b_tok.decode('ascii', 'replace')} vs {c_tok.decode('ascii', 'replace')} "
                    f"(abs={abs_err:.6g}, rel={rel_err:.3g}"
                )
                detail += f", ulp={ulp_err})" if ulp_err is not None else ")"
                return {
                    "ok": False,
                    "numeric_tokens": numeric_tokens,
                    "observed_error": {
                        "abs": max_abs if math.isfinite(max_abs) else None,
                        "rel": max_rel if math.isfinite(max_rel) else None,
                        "ulp": max_ulp_seen if max_ulp is not None else None,
                    },
                    "detail": detail,
                }
        if b_line[b_pos:] != c_line[c_pos:]:
            return {
                "ok": False,
                "numeric_tokens": numeric_tokens,
                "observed_error": None,
                "detail": (
                    f"non-numeric stdout differs at line {line_no} after its last number: "
                    f"{b_line[b_pos:][-24:]!r} vs {c_line[c_pos:][-24:]!r}"
                ),
            }

    return {
        "ok": True,
        "numeric_tokens": numeric_tokens,
        "observed_error": {
            "abs": max_abs if math.isfinite(max_abs) else None,
            "rel": max_rel if math.isfinite(max_rel) else None,
            "ulp": max_ulp_seen if max_ulp is not None else None,
        },
        "detail": None,
    }
