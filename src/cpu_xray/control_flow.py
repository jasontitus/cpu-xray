"""Import diagnostic LLVM source-coverage counts, never guessed CFG edges.

Accepts ``llvm-cov export -instr-profile merged.profdata instrumented_binary``
JSON (versions 2.x/3.x), after ``llvm-profdata merge``. Binary profraw/profdata
files are not JSON and are not accepted directly. LLVM's exported arrays are:
branch=[line,col,end_line,end_col,true,false,file_id,expanded_file_id,kind],
region=[line,col,end_line,end_col,count,file_id,expanded_file_id,kind].
See llvm/tools/llvm-cov/CoverageExporterJson.cpp in the LLVM project.

Output branches/regions retain coordinates, numeric kinds, file IDs and function
identities. Function branch records are authoritative when supplied; file views
and expansions are validated but never added to those duplicate counters. With
-skip-functions, file branches are used and expansion branches remain separate.
Current source/artifact/workload snapshots identify supplied files, not proof
that this export was generated from them or that diagnostic code equals release.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

from .workload import _count, _file_identity, _load_json, _object, _text


_MAX_COUNT = (1 << 63) - 1


def _array(value: Any, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return value


def _execution_count(value: Any, label: str) -> int:
    value = _count(value, label)
    if value > _MAX_COUNT:
        raise ValueError(f"{label} exceeds LLVM JSON's signed 64-bit counter range")
    return value


def _filenames(value: Any) -> list:
    names = [_text(name, "filename") for name in _array(value, "filenames")]
    if not names:
        raise ValueError("filenames must not be empty")
    return names


def _record(value: Any, *, branch: bool, filenames: list | None = None) -> dict:
    row = _array(value, "branch" if branch else "region")
    if len(row) != (9 if branch else 8):
        raise ValueError("LLVM branch/region array has an unexpected length")
    coordinates = [_count(v, "source coordinate") for v in row[:4]]
    if any(v == 0 for v in coordinates) or tuple(coordinates[:2]) > tuple(coordinates[2:]):
        raise ValueError("LLVM source range must have positive, ordered coordinates")
    offset = 6 if branch else 5
    file_id = _count(row[offset], "file_id")
    expanded = _count(row[offset + 1], "expanded_file_id")
    kind = _count(row[offset + 2], "region kind")
    if filenames is not None and (file_id >= len(filenames) or expanded >= len(filenames)):
        raise ValueError("LLVM region file ID is outside its filenames table")
    result = {"coordinates": coordinates, "file_id": file_id,
              "expanded_file_id": expanded, "kind": kind}
    if filenames is not None:
        result["source"] = filenames[file_id]
    if branch:
        true = _execution_count(row[4], "branch true count")
        false = _execution_count(row[5], "branch false count")
        count = true + false
        saturated = true == _MAX_COUNT or false == _MAX_COUNT
        result.update(true_count=true, false_count=false, count=count,
                      counts_may_be_saturated=saturated,
                      true_fraction=true / count if count and not saturated else None,
                      false_fraction=false / count if count and not saturated else None)
    else:
        result["count"] = _execution_count(row[4], "region count")
    return result


def _summary(value: Any) -> dict:
    summary = _object(value, "coverage summary")
    for name, value in summary.items():
        item = _object(value, f"summary.{name}")
        count = _execution_count(item.get("count"), f"summary.{name}.count")
        covered = _execution_count(item.get("covered"), f"summary.{name}.covered")
        if covered > count:
            raise ValueError(f"summary.{name}: covered exceeds count")
        if "notcovered" in item and _count(item["notcovered"], "notcovered") != count - covered:
            raise ValueError(f"summary.{name}: inconsistent notcovered count")
        percent = item.get("percent")
        if (type(percent) not in (float, int) or not 0 <= percent <= 100
                or not math.isfinite(percent)):
            raise ValueError(f"summary.{name}.percent must be finite and between 0 and 100")
        # LLVM's textual JSON percentage can be rounded. Empty summaries use
        # either 0 or 100 across LLVM releases and do not imply runtime counts.
        if count and abs(percent - 100 * covered / count) > 0.011:
            raise ValueError(f"summary.{name}: percent disagrees with covered/count")
    return summary


def _segment(value: Any) -> dict:
    row = _array(value, "segment")
    if len(row) != 6:
        raise ValueError("LLVM segment array must contain six fields")
    line, column = (_count(v, "segment coordinate") for v in row[:2])
    if not line or not column or any(type(v) is not bool for v in row[3:]):
        raise ValueError("LLVM segment requires positive coordinates and boolean flags")
    return {"line": line, "column": column, "count": _execution_count(row[2], "segment count"),
            "has_count": row[3], "is_region_entry": row[4], "is_gap_region": row[5]}


def _validate_mcdc(value: Any, version: str, filenames: list | None = None) -> None:
    # LLVM 2.x has no decision counters; 3.x adds a branch-like prefix.
    # Validate these records, but never add them to branch execution totals.
    legacy = version.startswith("2.")
    for row in _array(value, "mcdc_records"):
        row = _array(row, "mcdc record")
        if (len(row) != 7 if legacy else len(row) < 10):
            raise ValueError("LLVM MC/DC record has an unexpected version-specific layout")
        if legacy:
            coordinates = [_count(v, "source coordinate") for v in row[:4]]
            if any(v == 0 for v in coordinates) or tuple(coordinates[:2]) > tuple(coordinates[2:]):
                raise ValueError("LLVM source range must have positive, ordered coordinates")
            expanded = _count(row[4], "expanded_file_id")
            _count(row[5], "region kind")
            if filenames is not None and expanded >= len(filenames):
                raise ValueError("LLVM region file ID is outside its filenames table")
        else:
            _record(row[:9], branch=True, filenames=filenames)
        conditions = _array(row[6 if legacy else 9], "MC/DC conditions")
        if any(type(v) is not bool for v in conditions):
            raise ValueError("LLVM MC/DC condition coverage must be boolean")


def _source_provenance(source: str | Path, names: set[str]) -> dict:
    supplied = Path(source).resolve(strict=True)
    root = supplied if supplied.is_dir() else supplied.parent
    files = []
    unavailable = []
    seen = set()
    if supplied.is_file():
        files.append(_file_identity(supplied))
        seen.add(supplied)
    for name in sorted(names):
        candidate = Path(name)
        candidate = (candidate if candidate.is_absolute() else root / candidate).resolve()
        # Never search for a similarly named source or silently remap a build
        # machine's absolute path to a different local file.
        allowed = candidate == supplied if supplied.is_file() else candidate.is_relative_to(root)
        if not allowed or not candidate.is_file():
            unavailable.append(name)
        elif candidate not in seen:
            files.append(_file_identity(candidate))
            seen.add(candidate)
    if not files:
        raise ValueError("No exported source files resolve under the supplied source directory")
    return {"path": str(supplied), "files": files, "unavailable_exported_files": unavailable,
            "status": "current_snapshots_not_compile_time_verification"}


def import_control_flow(path: str | Path, *, source: str | Path,
                        artifact: str | Path, workload: str | Path) -> dict:
    """Validate a saved llvm-cov JSON export and attach diagnostic provenance.

    ``source`` is an existing file or a root for exact exported source paths;
    ``artifact`` is the instrumented executable, ``workload`` its input file.
    These supplied associations are explicitly unverified. Errors are ValueError
    or OSError. Zero-count frequencies are None; totals weight executions rather
    than taking an unweighted mean of site percentages. Counts may overlap:
    branch observations are not function calls, instructions, or elapsed time.
    """
    data, identity = _load_json(path)
    if data.get("type") != "llvm.coverage.json.export":
        raise ValueError("Expected llvm-cov export JSON, not profraw/profdata or a generic counter document")
    version = data.get("version")
    if not isinstance(version, str) or re.fullmatch(r"[23]\.\d+\.\d+", version) is None:
        raise ValueError("Supported LLVM coverage export versions are 2.x and 3.x")
    exports = _array(data.get("data"), "data")
    if not exports:
        raise ValueError("LLVM export data must not be empty")
    branches, regions, functions, file_views, expansions, scopes = [], [], [], [], [], []
    names: set[str] = set()
    for export_id, export in enumerate(exports):
        export = _object(export, "coverage export")
        if "totals" in export:
            _summary(export["totals"])
        function_rows = _array(export.get("functions", []), "functions")
        file_branches = []
        for file in _array(export.get("files"), "files"):
            file = _object(file, "file coverage")
            filename = _text(file.get("filename"), "filename")
            names.add(filename)
            file_context = {"export_id": export_id, "source": filename}
            parsed = [{**_record(row, branch=True), **file_context}
                      for row in _array(file.get("branches", []), "file branches")]
            file_branches.extend(parsed)
            view = {**file_context, "branches": parsed,
                    "segments": [_segment(row) for row in _array(file.get("segments", []), "segments")]}
            if "summary" in file:
                view["summary"] = _summary(file["summary"])
            file_views.append(view)
            _validate_mcdc(file.get("mcdc_records", []), version)
            for expansion_id, expansion in enumerate(_array(file.get("expansions", []), "expansions")):
                expansion = _object(expansion, "expansion")
                filenames = _filenames(expansion.get("filenames"))
                names.update(filenames)
                expansions.append({**file_context, "expansion_id": expansion_id, "filenames": filenames,
                                   "source_region": _record(expansion.get("source_region"), branch=False, filenames=filenames),
                                   "target_regions": [_record(row, branch=False, filenames=filenames)
                                                      for row in _array(expansion.get("target_regions"), "target_regions")],
                                   "branches": [_record(row, branch=True, filenames=filenames)
                                                for row in _array(expansion.get("branches", []), "expansion branches")]})
        use_functions = bool(function_rows) and all(isinstance(row, dict) and "branches" in row for row in function_rows)
        scopes.append({"export_id": export_id, "branch_scope": "function_records" if use_functions else "file_records_excluding_expansions"})
        if not use_functions:
            branches.extend(file_branches)
        for function_id, function in enumerate(function_rows):
            function = _object(function, "function")
            name = _text(function.get("name"), "function name")
            filenames = _filenames(function.get("filenames"))
            names.update(filenames)
            context = {"export_id": export_id, "function_id": function_id, "function": name}
            functions.append({**context, "filenames": filenames,
                              "count": _execution_count(function.get("count"), "function count")})
            parsed = [{**_record(row, branch=True, filenames=filenames), **context}
                      for row in _array(function.get("branches", []), "function branches")]
            if use_functions:
                branches.extend(parsed)
            regions.extend({**_record(row, branch=False, filenames=filenames), **context}
                           for row in _array(function.get("regions"), "function regions"))
            _validate_mcdc(function.get("mcdc_records", []), version, filenames)
    if not branches and not regions and not any(view["segments"] for view in file_views) and not expansions:
        raise ValueError("LLVM export has no detailed branch, region, or segment counts (summary-only export)")
    true = sum(row["true_count"] for row in branches)
    false = sum(row["false_count"] for row in branches)
    total = true + false
    saturated = any(row["counts_may_be_saturated"] for row in branches)
    for row in branches:
        row["observation_share"] = row["count"] / total if total and not saturated else None
    return {
        "version": 1, "mode": "diagnostic_control_flow", "llvm_export_version": version,
        "evidence_kind": "instrumented_coverage_diagnostic", "release_correspondence": False,
        "provenance": {"import": identity, "source": _source_provenance(source, names),
                       "artifact": {**_file_identity(artifact), "role": "supplied_instrumented_executable"},
                       "workload": _file_identity(workload),
                       "association_status": "caller_supplied_not_verified_against_export"},
        "scopes": scopes, "branches": branches, "regions": regions, "functions": functions,
        "file_views": file_views, "expansions": expansions,
        "summary": {"branch_sites": len(branches), "branch_observations": total,
                    "true_count": true, "false_count": false,
                    "counts_may_be_saturated": saturated,
                    "true_fraction": true / total if total and not saturated else None,
                    "false_fraction": false / total if total and not saturated else None},
        "limitations": ["Instrumented diagnostic counts are not release-PC correspondence, timing, or stall causes.",
                        "Source/artifact/workload are current supplied snapshots; the export does not verify their association.",
                        "Branch frequencies weight exported counts; overlapping regions and distinct branches are not additive work.",
                        "File/expansion views duplicate function records and are excluded from function-based totals.",
                        "Without function branches, file totals exclude expansion branches; missing branches are not known cold.",
                        "LLVM can clamp counters at INT64_MAX; saturated counts are lower bounds, not exact frequencies.",
                        "Numeric branch kinds and source coordinates are retained; native CFG edges are not inferred.",
                        "MC/DC decision/test-vector analysis is not performed."],
    }
