"""Source-only extraction of unambiguous, top-level Zig function definitions.

This is deliberately not a Zig compiler or dependency resolver. Release codegen
must come from a verified sampled artifact, not a C/Rust synthetic compilation.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int


def _tokens(source: str) -> list[_Token]:
    """Ignore Zig comments/literals without changing byte-string offsets."""
    tokens: list[_Token] = []
    i = 0
    while i < len(source):
        ch = source[i]
        if ch.isspace():
            i += 1
        elif source.startswith("//", i) or source.startswith("\\\\", i):
            end = source.find("\n", i)
            i = len(source) if end < 0 else end + 1
        elif ch in "\"'":
            start, quote = i, ch
            i += 1
            while i < len(source) and source[i] != quote:
                if source[i] in "\r\n":
                    raise ValueError("Unsupported or unterminated Zig string/character literal")
                i += 2 if source[i] == "\\" else 1
            if i >= len(source):
                raise ValueError("Unterminated Zig string/character literal")
            i += 1
            tokens.append(_Token("<literal>", start, i))
        elif ch.isascii() and (ch.isalpha() or ch == "_"):
            start = i
            i += 1
            while i < len(source) and source[i].isascii() and (source[i].isalnum() or source[i] == "_"):
                i += 1
            tokens.append(_Token(source[start:i], start, i))
        else:
            tokens.append(_Token(ch, i, i + 1))
            i += 1
    return tokens


def _definitions(source: str) -> list[tuple[str, int, int, str | None]]:
    tokens = _tokens(source)
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for i, token in enumerate(tokens):
        if token.text in ("(", "[", "{"):
            stack.append(i)
        elif token.text in (")", "]", "}"):
            if not stack or tokens[stack[-1]].text != {")": "(", "]": "[", "}": "{"}[token.text]:
                raise ValueError("Unbalanced Zig source delimiters")
            pairs[stack.pop()] = i
    if stack:
        raise ValueError("Unbalanced Zig source delimiters")

    definitions = []
    i = boundary = 0
    modifiers = {"pub", "inline", "export", "extern", "noinline"}
    while i < len(tokens):
        token = tokens[i]
        if token.text == "fn" and all(t.text in modifiers for t in tokens[boundary:i]):
            start = tokens[boundary].start
            if i + 2 >= len(tokens) or not re.fullmatch(r"[A-Za-z_]\w*", tokens[i + 1].text) or tokens[i + 2].text != "(":
                raise ValueError("Unsupported Zig function name or declaration")
            name = tokens[i + 1].text
            params_end = pairs[i + 2]
            body = params_end + 1
            while body < len(tokens) and tokens[body].text not in ("{", ";"):
                if tokens[body].text in ("(", "["):
                    body = pairs[body]
                body += 1
            if body == len(tokens):
                raise ValueError("Missing Zig function body or declaration terminator")
            if tokens[body].text == ";":
                i = boundary = body + 1
                continue
            end = pairs[body]
            header = {t.text for t in tokens[i + 3:body]}
            reason = None
            if header & {"comptime", "anytype", "type", "struct", "union", "enum", "opaque", "error"}:
                reason = "Generic or aggregate-return Zig signatures require compiler-backed extraction"
            if any(t.text == "fn" for t in tokens[body + 1:end]):
                reason = "Nested Zig function declarations require compiler-backed extraction"
            definitions.append((name, start, tokens[end].end, reason))
            i = boundary = end + 1
            continue
        if token.text in ("(", "[", "{"):
            i = pairs[i] + 1
            if token.text == "{":
                # Top-level test/comptime blocks need no semicolon. A following
                # declaration starts here, not at that block's opening keyword.
                boundary = i
            continue
        if token.text == ";":
            boundary = i + 1
        i += 1
    return definitions


def _zig_files(source_root: str | Path) -> list[Path]:
    root = Path(source_root).resolve()
    if root.is_file():
        if root.suffix != ".zig":
            raise ValueError("Zig extraction requires a .zig source file")
        return [root]
    if root.is_dir():
        excluded = {".git", ".zig-cache", ".zig-toolchain", "zig-out", "node_modules"}
        return sorted(p for p in root.rglob("*.zig") if not excluded.intersection(p.relative_to(root).parts))
    raise ValueError(f"Zig source does not exist: {root}")


def index_zig_source(source_root: str | Path):
    """Index supported top-level definitions, rejecting unsupported function syntax."""
    from .hotspot import SourceItem, _score_function_intensity

    items = []
    for path in _zig_files(source_root):
        source = path.read_text(encoding="utf-8")
        newlines = [i for i, ch in enumerate(source) if ch == "\n"]
        for name, start, end, reason in _definitions(source):
            if reason:
                raise ValueError(f"{path}:{name}: {reason}")
            excerpt = source[start:end]
            items.append(SourceItem(
                kind="fn", name=name, file_path=str(path),
                start_line=bisect_right(newlines, start) + 1,
                end_line=bisect_right(newlines, end - 1) + 1,
                is_inline=bool(re.match(r"(?:pub\s+)?inline\s+fn\b", excerpt)),
                source=excerpt, static_score=_score_function_intensity(excerpt),
            ))
    return items


def extract_zig_chunk(source_root: str | Path, target: str):
    """Return an ExtractedChunk for an exact top-level function or file:line.

    Supported qualified names are ``file_stem.function``. Nested containers,
    compiler-generated specializations, generics, and ambiguous names fail closed.
    Imports/constants are not evaluated and the excerpt is not self-contained.
    """
    from .hotspot import ExtractedChunk

    files = _zig_files(source_root)

    location = re.fullmatch(r"(.+):([0-9]+)", target)
    location_path = location.group(1) if location else None
    location_line = int(location.group(2)) if location else 0
    explicit = location_path is not None and (
        Path(location_path).is_absolute() or any(p in (".", "..") for p in location_path.split("/"))
    )
    if explicit:
        location_path = str(Path(location_path).resolve())
    matches = []
    for path in files:
        if location_path is not None and not (
            str(path) == location_path or (not explicit and str(path).endswith("/" + location_path))
        ):
            continue
        source = path.read_text(encoding="utf-8")
        newlines = [i for i, ch in enumerate(source) if ch == "\n"]
        for name, start, end, reason in _definitions(source):
            first = bisect_right(newlines, start) + 1
            last = bisect_right(newlines, end - 1) + 1
            selected = first <= location_line <= last if location else target in (name, f"{path.stem}.{name}")
            if selected:
                matches.append((path, source[start:end], first, last, reason))
    if len(matches) != 1:
        raise ValueError(
            f"{'Ambiguous' if matches else 'Missing or unsupported nested'} Zig function `{target}`; "
            "use an explicit .zig file and exact top-level name or file:line"
        )
    path, excerpt, first, last, reason = matches[0]
    if reason:
        raise ValueError(reason)
    limitations = [
        "Source excerpt only; imports, constants, types and comptime expressions are not resolved.",
        "Current source equivalence to the sampled release artifact is not verified.",
        "Synthetic Zig compilation is unavailable; use a verified sampled profile for codegen evidence.",
    ]
    return ExtractedChunk(
        target_function=target,
        file_path=str(path),
        start_line=first,
        end_line=last,
        language="zig",
        forbid_unsafe=False,
        no_std=False,
        msrv=None,
        function_source=excerpt,
        assembled_prompt_chunk=(
            f"// Zig source excerpt: {path}:{first}-{last}\n"
            + "\n".join("// " + limitation for limitation in limitations)
            + f"\n```zig\n{excerpt}\n```"
        ),
        preprocessing_provenance={
            "language": "zig", "method": "zig_top_level_source_excerpt",
            "synthetic_compilation_available": False, "dependencies_resolved": False,
            "source_equivalence_verified": False, "spliceable": False,
            "limitations": limitations,
        },
    )
