"""Compiler-selected C/C++ source contexts; never infer active code from raw branches."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, wraps
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import Any

from .cpu_profiles import CPUProfile, resolve_cpu_profile

C_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh"}
TU_SUFFIXES = {".c", ".cc", ".cpp", ".cxx"}


class CPreprocessingError(ValueError):
    """Missing, ambiguous, or unusable C/C++ compiler source context."""


def _context_errors(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except CPreprocessingError:
            raise
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            raise CPreprocessingError(str(exc)) from exc
    return wrapped


@dataclass
class CContext:
    entry: Path
    cwd: Path
    compiler: str
    flags: list[str]
    kind: str
    cpu: CPUProfile

    @property
    def language(self) -> str:
        """Honor the driver's language and the final explicit -x override."""
        explicit = None
        driver_cpp = bool(re.search(r"(?:clang\+\+|g\+\+|c\+\+)(?:-[\d.]+)?$", Path(self.compiler).name))
        args = iter(self.flags)
        for arg in args:
            if arg == "-x":
                explicit = next(args)
            elif arg.startswith("-x"):
                explicit = arg[2:]
            elif arg.startswith("--driver-mode="):
                driver_cpp = arg.split("=", 1)[1] == "g++"
            elif arg in {"-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros",
                         "-isysroot", "--sysroot", "-D", "-U", "-target", "--target", "-arch",
                         "-mcpu", "-march", "-std", "-B", "-F", "-iframework", "-resource-dir",
                         "-Xclang", "-Xpreprocessor", "-mllvm"}:
                next(args)
        if explicit in ("c", "c-header", "cpp-output"):
            return "c"
        if explicit in ("c++", "c++-header", "c++-cpp-output"):
            return "cpp"
        if explicit not in (None, "none"):
            raise CPreprocessingError(f"Unsupported extraction language: {explicit}")
        return "cpp" if driver_cpp or self.entry.suffix in (".cc", ".cpp", ".cxx", ".hpp", ".ii") else "c"

    def provenance(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "entry": str(self.entry), "cwd": str(self.cwd),
            "compiler": self.compiler, "flags": self.flags, "requested_cpu": self.cpu.cpu_id,
            "language": self.language,
            "production_equivalent": False,
            "limitations": "Active preprocessed source; standalone compiler evidence, not release/ThinLTO equivalence. Retention may add used/noinline.",
            "source_representation": "compiler-preprocessed text; locations are compiler-reported original source spans, not verbatim source",
        }


def _clean_flags(args: list[str], entry: Path, cwd: Path, *, compile_command: bool = False) -> list[str]:
    flags: list[str] = []
    language = input_language = None
    input_seen = False
    paired = {"-o", "-MF", "-MT", "-MQ", "-MJ", "--serialize-diagnostics"}
    takes_value = {"-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros", "-isysroot", "--sysroot", "-D", "-U", "-x", "-target", "--target", "-arch", "-mcpu", "-march", "-std", "-B", "-F", "-iframework", "-resource-dir", "-Xclang", "-Xpreprocessor", "-mllvm"}
    it = iter(args)
    for arg in it:
        if arg.startswith("@"):
            raise ValueError("Response files are unsupported build contexts; expand arguments explicitly")
        if arg in paired:
            if next(it, None) is None:
                raise ValueError(f"Missing argument for {arg}")
        elif arg in {"-c", "-S", "-E", "-emit-llvm", "-M", "-MM", "-MD", "-MMD", "-MP", "-MG"}:
            continue
        elif any(arg.startswith(prefix) and arg != prefix for prefix in paired):
            continue
        elif arg == "-x":
            language = next(it, None)
            if language is None:
                raise ValueError("Missing argument for -x")
        elif arg.startswith("-x"):
            language = arg[2:]
        elif arg in takes_value:
            value = next(it, None)
            if value is None or value.startswith("@"):
                raise ValueError(f"Missing or unsupported argument for {arg}")
            flags.extend((arg, value))
        elif not arg.startswith("-"):
            if (cwd / arg).resolve() != entry:
                raise ValueError(f"Unexpected input in compile context: {arg}")
            if input_seen:
                raise ValueError("Ambiguous multiple inputs in compile context")
            input_seen = True
            input_language = language
        else:
            flags.append(arg)
    if compile_command:
        if not input_seen:
            raise ValueError("Compile command does not contain the selected translation unit")
        # -x applies to following inputs only. Later switches must not change
        # this TU when the original input is removed and re-appended for -E/-S.
        language = input_language
    if language is not None:
        flags.extend(("-x", language))
    return flags


@_context_errors
def resolve_c_context(source: str | Path, *, cpu=None, compile_commands=None,
                      translation_unit=None, extra_cflags=None) -> CContext:
    from .ir_asm_analyzer import _find_llvm_tool

    root = Path(source).resolve()
    prof = cpu if isinstance(cpu, CPUProfile) else resolve_cpu_profile(cpu)
    entry = Path(translation_unit).resolve() if translation_unit else None
    if compile_commands is not None:
        database = Path(compile_commands).resolve()
        if database.is_dir():
            database /= "compile_commands.json"
        try:
            records = json.loads(database.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read compile commands: {exc}") from exc
        if not isinstance(records, list):
            raise ValueError("Compile commands must be an array")
        candidates = []
        for record in records:
            if not isinstance(record, dict) or not all(isinstance(record.get(k), str) for k in ("directory", "file")):
                raise ValueError("Malformed compile command entry")
            cwd = (database.parent / record["directory"]).resolve()
            file = (cwd / record["file"]).resolve()
            if (entry is not None and file == entry) or (entry is None and (file == root or (root.is_dir() and file.is_relative_to(root)))):
                candidates.append((record, cwd, file))
        if len(candidates) != 1:
            raise ValueError("Missing or ambiguous compile context; select one translation unit and one database entry")
        record, cwd, entry = candidates[0]
        if "arguments" in record:
            argv = record["arguments"]
            if not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
                raise ValueError("Compile arguments must be strings")
        else:
            command = record.get("command", "")
            if not isinstance(command, str) or any(ch in command for ch in ("$", "`", "\n")):
                raise ValueError("Shell expansion is unsupported in compile commands")
            lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|<>()")
            lexer.whitespace_split = True
            argv = list(lexer)
            if any(a and all(c in ";&|<>()" for c in a) for a in argv):
                raise ValueError("Shell operators are unsupported in compile commands")
        if not argv or not re.fullmatch(r"(?:[\w.-]+-)?(?:clang\+\+|clang|gcc|g\+\+|cc|c\+\+)(?:-[\d.]+)?", Path(argv[0]).name):
            raise ValueError("Build context must invoke a compiler directly, not a shell or wrapper")
        compiler = str((cwd / argv[0]).absolute()) if "/" in argv[0] else shutil.which(argv[0])
        if not compiler:
            raise ValueError(f"Build compiler unavailable: {argv[0]}")
        flags = _clean_flags(argv[1:], entry, cwd, compile_command=True)
        kind = "compile_commands"
    else:
        if entry is None:
            if root.is_dir():
                units = sorted(p for p in root.rglob("*") if p.suffix in TU_SUFFIXES and not {".git", "target", "node_modules"}.intersection(p.parts))
                if len(units) != 1:
                    raise ValueError("Missing or ambiguous C translation unit; supply translation_unit")
                entry = units[0]
            elif root.suffix in TU_SUFFIXES:
                entry = root
            else:
                raise ValueError("C/C++ header extraction requires an explicit translation_unit")
        cwd = Path.cwd()
        cpp = entry.suffix in {".cc", ".cpp", ".cxx"}
        compiler = _find_llvm_tool("clang++" if cpp else "clang")
        if not compiler:
            raise ValueError("C/C++ compiler unavailable")
        flags = ["-O3", "-gline-tables-only", "-I", str(entry.parent),
                 "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize", "-Rpass-analysis=loop-vectorize"]
        flags.extend(["-target", prof.llvm_mtriple,
                      f"-march={prof.llvm_mcpu}" if prof.isa == "x86_64" else f"-mcpu={prof.llvm_mcpu}"])
        kind = "synthetic_standalone"
    if not entry.is_file() or not cwd.is_dir():
        raise ValueError("Missing translation unit or build working directory")
    flags.extend(_clean_flags(list(extra_cflags or []), entry, cwd))
    context = CContext(entry, cwd, compiler, flags, kind, prof)
    if context.language == "cpp" and kind == "synthetic_standalone" and not any(arg == "-std" or arg.startswith("-std=") for arg in flags):
        flags.append("-std=c++17")
    return context


@_context_errors
def preprocess(context: CContext) -> tuple[str, list[Path]]:
    from .ir_asm_analyzer import _parse_make_dependencies, _unsupported_cpu_diagnostic

    with tempfile.TemporaryDirectory() as tmp:
        depfile = Path(tmp) / "includes.d"
        result = subprocess.run(
            [context.compiler, *context.flags, "-E", str(context.entry), "-MD", "-MF", str(depfile), "-MT", "cpu_xray"],
            cwd=context.cwd, capture_output=True, text=True, timeout=30,
        )
        if result.returncode or _unsupported_cpu_diagnostic(result.stderr):
            raise ValueError(f"C preprocessing failed for {context.cpu.cpu_id}: {result.stderr[-1200:]}")
        if not depfile.is_file():
            raise ValueError("C preprocessing produced no dependency provenance")
        dependencies = sorted({context.entry, *((context.cwd / p).resolve() for p in _parse_make_dependencies(depfile.read_text()))})
    return result.stdout, dependencies


@_context_errors
def active_items(context: CContext):
    from .hotspot import _scan_c_items_linear

    text, dependencies = preprocess(context)
    dependency_set = set(dependencies)
    lines: list[str] = []
    locations: list[tuple[Path | None, int]] = []
    file: Path | None = None
    line_no = 0
    for line in text.splitlines():
        marker = re.match(r'^\s*#\s+(\d+)\s+("(?:[^"\\]|\\.)*")', line)
        if marker:
            name = json.loads(marker.group(2))
            candidate = (context.cwd / name).resolve() if not name.startswith("<") else None
            file = candidate if candidate in dependency_set else None
            line_no = int(marker.group(1))
            # A directive resets the scanner's declaration boundary as well.
            lines.append("#\n")
            locations.append((None, 0))
        else:
            lines.append(line + "\n")
            locations.append((file, line_no))
            line_no += 1
    items = _scan_c_items_linear(context.entry, "".join(lines), [ln.rstrip("\n") for ln in lines], {})
    active = []
    for item in items:
        mapped = [(p, n) for p, n in locations[item.start_line - 1:item.end_line] if p is not None and n > 0]
        if not mapped or len({p for p, _ in mapped}) != 1:
            continue
        item.file_path = str(mapped[0][0])
        item.start_line = mapped[0][1]
        item.end_line = mapped[-1][1]
        item.source = "\n".join(line for line in item.source.splitlines() if line != "#")
        if item.end_line < item.start_line:
            continue
        active.append(item)
    provenance = context.provenance()
    provenance["dependency_paths"] = [str(p) for p in dependencies]
    return active, provenance


def original_span(item) -> tuple[int, int] | None:
    """Validate whole raw declaration boundaries before allowing source rewrites."""
    from .hotspot import _find_matching_brace, _scan_c_items_linear

    path = Path(item.file_path)
    text = path.read_text()
    if re.search(r"^\s*#\s*(?:line\b|\d)", text, re.MULTILINE):
        return None
    lines = text.splitlines()
    candidates = [
        candidate for candidate in _scan_c_items_linear(path, text, lines, {})
        if candidate.kind == "fn" and candidate.name == item.name
        and candidate.start_line <= item.start_line <= item.end_line <= candidate.end_line
    ]
    if len(candidates) != 1:
        return None
    candidate = candidates[0]
    snippet = "\n".join(lines[candidate.start_line - 1:candidate.end_line])
    declaration = re.search(rf"\b{re.escape(item.name)}\s*\([^;{{}}]*\)\s*\{{", snippet)
    if declaration is None or any(c in snippet[:declaration.start()] for c in ";{}#"):
        return None
    closing = _find_matching_brace(snippet, declaration.end() - 1)
    if snippet[closing + 1:].strip():
        return None
    return candidate.start_line, candidate.end_line


@_context_errors
@lru_cache(maxsize=32)
def canonical_cpu(compiler: str, version: str, triple: str, cpu: str, isa: str) -> str:
    """Ask the same driver to resolve CPU aliases without compiling user code."""
    option = f"-march={cpu}" if isa == "x86_64" else f"-mcpu={cpu}"
    result = subprocess.run(
        [compiler, "-target", triple, option, "-x", "c", "-c", "-###", "-"],
        input="", capture_output=True, text=True, timeout=10,
    )
    matches = set(re.findall(r'"-target-cpu"\s+"([^"]+)"', result.stderr))
    if result.returncode or len(matches) != 1:
        raise CPreprocessingError("Compiler cannot establish canonical requested CPU context")
    return matches.pop()
