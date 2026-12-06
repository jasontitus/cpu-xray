"""Bounded JSON byte telemetry and explicitly instrumented algorithm counters.

``analyze_workload`` scans one file, not parser executions or a corpus of records.
String lengths are encoded payload bytes (escapes are not decoded); logarithmic
length buckets keep memory bounded. Structural popcounts include only {}[],:.

Instrumented input schema (version 1)::

    {"version": 1,
     "provenance": {"source": {"path": "...", "sha256": "..."},
                    "workload": {"path": "...", "sha256": "..."},
                    "artifact": {"path": "...", "sha256": "..."}},
     "counters": {"matches": {"value": 10, "unit": "matches"}},
     "histograms": {"match_length": {"unit": "bytes", "bins": [
         {"value": 4, "count": 10}], "total_count": 10}}}

Histogram values are exact nonnegative numeric observations, not inferred range
bounds. Counts are integers; total_count is optional but must agree when given.
Provenance is a producer assertion, not verification of local files or execution.
Names/units are algorithm-independent (e.g. offsets, search depth, iterations).
"""
from __future__ import annotations

import codecs
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


_CHUNK_SIZE = 65536
_MAX_BLOCK_SIZE = 1048576


def _count(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _object(value: Any, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON number: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return number


def _load_json(path: str | Path) -> tuple[dict, dict]:
    # Decode and hash the same bytes, so the reported identity is the imported
    # export rather than a potentially changed second read.
    raw = Path(path).read_bytes()
    payload = json.loads(raw, object_pairs_hook=_unique_object,
                         parse_constant=_reject_constant, parse_float=_finite_float)
    return _object(payload, "document"), {
        "path": str(Path(path).resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }


def _file_identity(path: str | Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {"path": str(Path(path).resolve()), "sha256": digest.hexdigest(), "bytes": size}


def analyze_workload(path: str | Path, format: str = "json", block_size: int = 64) -> dict:
    """Return lexical byte/length distributions without validating JSON grammar.

    Blocks start at byte zero; the nonempty tail is one observed block. Empty
    denominators produce None, not a claim of 0% or 100%. A block is ASCII iff
    every byte is below 128. UTF-8 validation is separate from JSON validity.
    Memory is O(block_size + log(max string length)); block_size <= 1 MiB.
    """
    if format != "json":
        raise ValueError("Only lexical format='json' is supported")
    if type(block_size) is not int or not 1 <= block_size <= _MAX_BLOCK_SIZE:
        raise ValueError("block_size must be an integer between 1 and 1048576")
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    utf8_valid, code_points = True, 0
    total = ascii_bytes = blocks = ascii_blocks = full_blocks = ascii_full_blocks = 0
    structural_count = whitespace_count = 0
    structurals = {chr(byte): 0 for byte in b"{}[],:"}
    popcounts: dict[str, int] = {}
    length_histogram: dict[str, int] = {}
    started = completed = escaped_strings = escape_sequences = payload_bytes = 0
    complete_bytes = maximum_length = 0
    in_string = pending_escape = has_escape = False
    current_length = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(block_size)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
            blocks += 1
            is_ascii = chunk.isascii()
            ascii_blocks += is_ascii
            if len(chunk) == block_size:
                full_blocks += 1
                ascii_full_blocks += is_ascii
            if utf8_valid:
                try:
                    code_points += len(decoder.decode(chunk))
                except UnicodeDecodeError:
                    utf8_valid = False
            popcount = 0
            for byte in chunk:
                ascii_bytes += byte < 128
                if in_string:
                    if pending_escape:
                        pending_escape = False
                    elif byte == 34:
                        in_string = False
                        completed += 1
                        escaped_strings += has_escape
                        complete_bytes += current_length
                        maximum_length = max(maximum_length, current_length)
                        if current_length == 0:
                            bucket = "0"
                        else:
                            lower = 1 << (current_length.bit_length() - 1)
                            bucket = f"{lower}-{2 * lower - 1}"
                        length_histogram[bucket] = length_histogram.get(bucket, 0) + 1
                        continue
                    elif byte == 92:
                        pending_escape = has_escape = True
                        escape_sequences += 1
                    current_length += 1
                    payload_bytes += 1
                elif byte == 34:
                    in_string = True
                    pending_escape = has_escape = False
                    current_length = 0
                    started += 1
                elif byte in b"{}[],:" or byte in b" \t\n\r":
                    if byte in b"{}[],:":
                        structurals[chr(byte)] += 1
                        popcount += 1
                    else:
                        whitespace_count += 1
            structural_count += popcount
            key = str(popcount)
            popcounts[key] = popcounts.get(key, 0) + 1
    if utf8_valid:
        try:
            code_points += len(decoder.decode(b"", final=True))
        except UnicodeDecodeError:
            utf8_valid = False
    return {
        "version": 1, "mode": "workload_lexical", "format": format,
        "evidence_kind": "lexical_bytes_not_parser_runtime",
        "json_validated": False,
        "provenance": {"workload": {"path": str(Path(path).resolve()),
                                    "sha256": digest.hexdigest(), "bytes": total}},
        "bytes": total, "ascii_bytes": ascii_bytes, "non_ascii_bytes": total - ascii_bytes,
        "utf8_valid": utf8_valid, "unicode_code_points": code_points if utf8_valid else None,
        "structural_bytes": structural_count, "structurals": structurals,
        "structural_definition": "{}[],: outside strings; excludes quotes and scalar-start pseudo-structurals",
        "whitespace_bytes_outside_strings": whitespace_count,
        "blocks": {"size": block_size, "count": blocks, "full_count": full_blocks,
                   "tail_bytes": total % block_size, "ascii_count": ascii_blocks,
                   "ascii_fraction": ascii_blocks / blocks if blocks else None,
                   "ascii_full_fraction": ascii_full_blocks / full_blocks if full_blocks else None,
                   "structural_popcount_histogram": popcounts},
        "strings": {"started": started, "completed": completed,
                    "escaped_completed": escaped_strings, "escape_sequences": escape_sequences,
                    "payload_bytes": payload_bytes,
                    "escape_density_per_payload_byte": escape_sequences / payload_bytes if payload_bytes else None,
                    "completed_payload_bytes": complete_bytes,
                    "max_completed_length_bytes": maximum_length if completed else None,
                    "length_histogram_bytes": length_histogram,
                    "unterminated": in_string, "trailing_escape": pending_escape,
                    "unfinished_length_bytes": current_length if in_string else 0},
        "short_input": {"scope": "one_file_not_runtime_call_lengths", "empty": total == 0,
                        "bytes": total, "less_than_one_block": total < block_size,
                        "at_most_one_block": total <= block_size},
        "limitations": ["Lexical scanning does not validate JSON, escape syntax, or parser behavior.",
                        "String lengths count encoded payload bytes, not decoded characters.",
                        "ASCII fractions include the nonempty tail; full-block fraction is separate.",
                        "One file is one input; record boundaries and runtime call sizes are unknown.",
                        "Distributions are not timing, branch frequency, or causal bottleneck evidence."],
    }


def import_telemetry(path: str | Path) -> dict:
    """Validate generic instrumented counters/histograms and producer provenance."""
    data, identity = _load_json(path)
    if type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Telemetry version must be 1")
    supplied = _object(data.get("provenance"), "provenance")
    provenance = {}
    for key in ("source", "workload", "artifact"):
        item = _object(supplied.get(key), f"provenance.{key}")
        name = _text(item.get("path"), f"provenance.{key}.path")
        digest = item.get("sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise ValueError(f"provenance.{key}.sha256 must be a SHA-256 hex digest")
        provenance[key] = {"path": name, "sha256": digest.lower()}
    counters = {}
    for name, item in _object(data.get("counters", {}), "counters").items():
        _text(name, "counter name")
        item = _object(item, f"counter {name}")
        counters[name] = {"value": _count(item.get("value"), f"counter {name}.value"),
                          "unit": _text(item.get("unit"), f"counter {name}.unit")}
    histograms = {}
    for name, item in _object(data.get("histograms", {}), "histograms").items():
        _text(name, "histogram name")
        item = _object(item, f"histogram {name}")
        unit = _text(item.get("unit"), f"histogram {name}.unit")
        bins = item.get("bins")
        if not isinstance(bins, list):
            raise ValueError(f"histogram {name}.bins must be an array")
        seen = set()
        validated = []
        total = 0
        for entry in bins:
            entry = _object(entry, f"histogram {name} bin")
            value = entry.get("value")
            if (type(value) not in (int, float) or value < 0
                    or (type(value) is float and not math.isfinite(value))):
                raise ValueError(f"histogram {name} values must be finite nonnegative numbers")
            if value in seen:
                raise ValueError(f"histogram {name} contains duplicate values")
            seen.add(value)
            count = _count(entry.get("count"), f"histogram {name} bin count")
            total += count
            validated.append({"value": value, "count": count})
        if "total_count" in item and _count(item["total_count"], f"histogram {name}.total_count") != total:
            raise ValueError(f"histogram {name}.total_count disagrees with bin counts")
        histograms[name] = {"unit": unit, "bins": validated, "total_count": total}
    if not counters and not histograms:
        raise ValueError("Telemetry requires at least one counter or histogram")
    return {"version": 1, "mode": "instrumented_telemetry",
            "evidence_kind": "instrumented_runtime_diagnostic", "release_correspondence": False,
            "provenance": {**provenance, "import": identity, "identity_status": "producer_asserted"},
            "counters": counters, "histograms": histograms,
            "limitations": ["Producer-supplied identities and instrumentation semantics are not independently verified.",
                            "Diagnostic counters do not establish release behavior, timing, or a causal bottleneck."]}
