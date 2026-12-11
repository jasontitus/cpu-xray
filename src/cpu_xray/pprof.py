"""Read pprof profiles (Go `-cpuprofile`, `net/http/pprof`, pprof-rs, gperftools via `pprof -proto`).

`cpu-xray pprof PROFILE` ranks functions for discovery, like `discover` does for
`perf`: flat (leaf) share, cumulative share, and an *attributed* share that
charges runtime and standard-library leaf time to the nearest project frame
on the stack (a `strings.Index` in a loop is charged to the loop's function).
Sampled profiles carry sampling error and give no acceptance evidence; time a
change with `iterate`/`abba`.

The protobuf decoder is self-contained (no dependencies) and reads only the
fields used here: sample types, samples, locations (with inlined lines),
functions, the string table, period and duration.
"""
from __future__ import annotations

import gzip
from pathlib import Path
import re
from typing import Any


class PprofError(ValueError):
    pass


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if pos >= len(data):
            raise PprofError("truncated varint")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise PprofError("varint too long")


def _fields(data: bytes):
    """Yield (field number, wire type, value) for one message; value is int or bytes."""
    pos = 0
    while pos < len(data):
        key, pos = _varint(data, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(data, pos)
        elif wire == 2:
            length, pos = _varint(data, pos)
            if pos + length > len(data):
                raise PprofError("truncated field")
            value, pos = data[pos:pos + length], pos + length
        elif wire == 1:
            value, pos = int.from_bytes(data[pos:pos + 8], "little"), pos + 8
        elif wire == 5:
            value, pos = int.from_bytes(data[pos:pos + 4], "little"), pos + 4
        else:
            raise PprofError(f"unsupported wire type {wire}")
        yield number, wire, value


def _repeated_ints(wire: int, value, out: list[int], *, signed: bool = False) -> None:
    """Append a repeated integer field, packed (wire type 2) or not."""
    if wire == 2:
        pos = 0
        while pos < len(value):
            item, pos = _varint(value, pos)
            out.append(item - (1 << 64) if signed and item >= 1 << 63 else item)
    else:
        out.append(value - (1 << 64) if signed and value >= 1 << 63 else value)


def parse_profile(data: bytes) -> dict[str, Any]:
    """Decode a pprof `Profile` message (gzip-compressed or raw)."""
    if data[:2] == b"\x1f\x8b":
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError) as error:
            raise PprofError(f"bad gzip data: {error}") from None
    strings: list[str] = []
    sample_types: list[tuple[int, int]] = []
    samples: list[tuple[list[int], list[int]]] = []
    locations: dict[int, list[tuple[int, int]]] = {}
    functions: dict[int, tuple[int, int, int]] = {}
    profile: dict[str, Any] = {"period": 0, "duration_nanos": 0, "default_sample_type": 0, "period_type": None}
    for number, wire, value in _fields(data):
        if number == 1 and wire == 2:
            fields = {n: v for n, _, v in _fields(value)}
            sample_types.append((fields.get(1, 0), fields.get(2, 0)))
        elif number == 2 and wire == 2:
            loc_ids: list[int] = []
            values: list[int] = []
            for n, w, v in _fields(value):
                if n == 1:
                    _repeated_ints(w, v, loc_ids)
                elif n == 2:
                    _repeated_ints(w, v, values, signed=True)
            samples.append((loc_ids, values))
        elif number == 4 and wire == 2:
            loc_id = 0
            lines: list[tuple[int, int]] = []
            for n, w, v in _fields(value):
                if n == 1:
                    loc_id = v
                elif n == 4 and w == 2:
                    line = {ln: lv for ln, _, lv in _fields(v)}
                    lines.append((line.get(1, 0), line.get(2, 0)))
            locations[loc_id] = lines
        elif number == 5 and wire == 2:
            fields = {n: v for n, _, v in _fields(value)}
            functions[fields.get(1, 0)] = (fields.get(2, 0), fields.get(4, 0), fields.get(5, 0))
        elif number == 6 and wire == 2:
            strings.append(value.decode("utf-8", errors="replace"))
        elif number == 10 and wire == 0:
            profile["duration_nanos"] = value
        elif number == 11 and wire == 2:
            fields = {n: v for n, _, v in _fields(value)}
            profile["period_type"] = (fields.get(1, 0), fields.get(2, 0))
        elif number == 12 and wire == 0:
            profile["period"] = value
        elif number == 14 and wire == 0:
            profile["default_sample_type"] = value
    if not strings or strings[0] != "":
        raise PprofError("not a pprof profile (string table must start with an empty string)")

    def text(index: int) -> str:
        return strings[index] if 0 <= index < len(strings) else ""

    profile["sample_types"] = [(text(t), text(u)) for t, u in sample_types]
    profile["default_sample_type"] = text(profile["default_sample_type"])
    if profile["period_type"]:
        profile["period_type"] = (text(profile["period_type"][0]), text(profile["period_type"][1]))
    profile["functions"] = {fid: (text(name), text(filename), start) for fid, (name, filename, start)
                            in functions.items()}
    profile["locations"] = locations
    profile["samples"] = samples
    return profile


_GO_STDLIB_FIRST = re.compile(r"^[A-Za-z0-9_\-]+$")


def go_package(function: str) -> str:
    """Package path of a Go symbol: `github.com/a/b.(*T).M` -> `github.com/a/b`, `main.f` -> `main`."""
    slash = function.rfind("/")
    dot = function.find(".", slash + 1)
    return function[:dot] if dot > 0 else function


def go_module(root: Path) -> tuple[Path | None, str | None]:
    """The nearest go.mod at or above `root`, and its module path."""
    for directory in [root, *root.parents]:
        mod = directory / "go.mod"
        if mod.is_file():
            for line in mod.read_text(errors="replace").splitlines():
                parts = line.split("//", 1)[0].split()
                if len(parts) >= 2 and parts[0] == "module":
                    return directory, parts[1].strip('"')
            return directory, None
    return None, None


def _is_library_name(function: str) -> bool:
    """Go runtime/standard library, or Rust/C++ standard library names."""
    if function.startswith(("std::", "core::", "alloc::", "<std::", "<core::", "<alloc::", "__gnu_cxx::",
                            "__libc_", "_IO_", "__GI_")):
        return True
    package = go_package(function)
    first = package.split("/", 1)[0]
    # Go standard-library import paths have no dot in their first element; `main` is the program.
    return "." not in first and package != "main" and package != function and bool(_GO_STDLIB_FIRST.match(first))


def analyze_profile(profile: dict[str, Any], *, sample_type: str | None = None, project_root: Path | None = None,
                    top_k: int = 25) -> dict[str, Any]:
    types = profile["sample_types"]
    if not types:
        raise PprofError("profile has no sample types")
    names = [t for t, _ in types]
    if sample_type is not None:
        if sample_type not in names:
            raise PprofError(f"sample type {sample_type!r} not in profile (have: {', '.join(names)})")
        index = names.index(sample_type)
    elif profile["default_sample_type"] in names:
        index = names.index(profile["default_sample_type"])
    elif "cpu" in names:
        index = names.index("cpu")
    else:
        index = len(names) - 1
    unit = types[index][1]

    root = project_root.resolve() if project_root is not None else None
    module_dir, module = go_module(root) if root is not None else (None, None)
    file_cache: dict[str, bool] = {}

    def project_file(path: str) -> bool:
        if path not in file_cache:
            inside = False
            if root is not None and path:
                try:
                    inside = Path(path).resolve().is_relative_to(root)
                except (OSError, ValueError):
                    inside = False
            file_cache[path] = inside
        return file_cache[path]

    def is_project(function: str, path: str) -> bool:
        if _is_library_name(function):
            return False
        if module:
            package = go_package(function)
            if package == module or package.startswith(module + "/") or package == "main":
                return True
            # Another module: a dependency unless its source sits inside the project tree.
            return project_file(path) and not ("/pkg/mod/" in path or "/vendor/" in path)
        if root is not None:
            return project_file(path)
        return True

    functions = profile["functions"]
    flat: dict[str, int] = {}
    cumulative: dict[str, int] = {}
    attributed: dict[str, int] = {}
    attributed_lines: dict[str, dict[int, int]] = {}
    flat_lines: dict[str, dict[int, int]] = {}
    meta: dict[str, tuple[str, bool]] = {}
    total = 0
    unattributed = 0
    for loc_ids, values in profile["samples"]:
        if index >= len(values):
            continue
        value = values[index]
        if value == 0:
            continue
        total += value
        frames: list[tuple[str, str, int]] = []  # leaf first
        for loc_id in loc_ids:
            for function_id, line in profile["locations"].get(loc_id, []):
                name, path, _ = functions.get(function_id, (f"0x{loc_id:x}", "", 0))
                frames.append((name or "?", path, line))
        if not frames:
            continue
        for name, path, _ in frames:
            if name not in meta:
                meta[name] = (path, is_project(name, path))
        leaf, _, leaf_line = frames[0]
        flat[leaf] = flat.get(leaf, 0) + value
        flat_lines.setdefault(leaf, {})[leaf_line] = flat_lines.setdefault(leaf, {}).get(leaf_line, 0) + value
        for name in {name for name, _, _ in frames}:
            cumulative[name] = cumulative.get(name, 0) + value
        owner = next(((name, line) for name, _, line in frames if meta[name][1]), None)
        if owner is None:
            unattributed += value
        else:
            attributed[owner[0]] = attributed.get(owner[0], 0) + value
            lines = attributed_lines.setdefault(owner[0], {})
            lines[owner[1]] = lines.get(owner[1], 0) + value

    def share(amount: int) -> float:
        return round(100.0 * amount / total, 2) if total else 0.0

    rows = []
    for name in sorted(attributed, key=lambda n: attributed[n], reverse=True)[:top_k]:
        lines = attributed_lines.get(name) or {}
        hot_line = max(lines.items(), key=lambda item: item[1])[0] if lines else None
        path = meta[name][0]
        rows.append({
            "function": name, "file": path, "hot_line": hot_line or None,
            "attributed_pct": share(attributed[name]), "flat_pct": share(flat.get(name, 0)),
            "cumulative_pct": share(cumulative.get(name, 0)),
        })
    library_leaves = sorted(((n, v) for n, v in flat.items() if not meta[n][1]), key=lambda item: item[1],
                            reverse=True)[:10]
    notes = []
    if module:
        notes.append(f"Project code: Go module `{module}` ({module_dir}).")
    elif root is not None:
        notes.append(f"Project code: functions whose source is under {root}.")
    else:
        notes.append("No project root given: every non-standard-library function is treated as project code.")
    if total and unattributed / total > 0.2:
        notes.append(f"{share(unattributed)}% of samples have no project frame on the stack "
                     "(runtime background work: GC, scheduler); see the library table.")
    return {
        "sample_type": names[index], "unit": unit, "sample_types": names, "total": total,
        "samples": len(profile["samples"]), "duration_s": round(profile["duration_nanos"] / 1e9, 3),
        "period": profile["period"], "unattributed_pct": share(unattributed),
        "functions": rows,
        "library_leaves": [{"function": n, "flat_pct": share(v)} for n, v in library_leaves],
        "notes": notes,
    }


def load_profile(path: str | Path) -> dict[str, Any]:
    return parse_profile(Path(path).read_bytes())


def render_pprof(report: dict[str, Any], source: str) -> str:
    lines = [f"# pprof: `{source}`", ""]
    lines.append(f"- **Sample type:** `{report['sample_type']}` ({report['unit']}), {report['samples']} samples"
                 + (f" over {report['duration_s']} s" if report["duration_s"] else ""))
    lines.append("- **Attributed** charges standard-library and runtime leaf time to the nearest project frame; "
                 "**flat** is time in the function itself; **cumulative** includes callees.")
    lines.append("- Sampled data has sampling error and is discovery evidence only: time a change with "
                 "`cpu-xray iterate` or `abba`.")
    for note in report["notes"]:
        lines.append(f"- {note}")
    lines += ["", "| # | Function | Attributed % | Flat % | Cumulative % | Hot line |", "|---|---|---|---|---|---|"]
    for rank, row in enumerate(report["functions"], start=1):
        where = f"{row['file']}:{row['hot_line']}" if row["hot_line"] else (row["file"] or "")
        lines.append(f"| {rank} | `{row['function']}` | {row['attributed_pct']} | {row['flat_pct']} | "
                     f"{row['cumulative_pct']} | `{where}` |")
    if report["library_leaves"]:
        lines += ["", "Hottest library leaves (already included in the attributed column above):", ""]
        lines += ["| Function | Flat % |", "|---|---|"]
        lines += [f"| `{row['function']}` | {row['flat_pct']} |" for row in report["library_leaves"]]
    return "\n".join(lines) + "\n"
