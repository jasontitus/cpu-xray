"""Compiler-selected C/C++ source contexts; never infer active code from raw branches."""
from __future__ import annotations

from dataclasses import dataclass, field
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

C_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".m", ".mm", ".h", ".hpp", ".hh", ".hxx"}
TU_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".m", ".mm"}

# Target selectors are replaced, not appended: forwarded cc1 options can take
# precedence over driver options even when the requested driver flags come last.
_TARGET_VALUE_FLAGS = {
    "-target", "--target", "-arch", "-mcpu", "-march", "-mtune",
    "-triple", "-target-cpu", "-tune-cpu", "-target-feature",
}
_TARGET_SWITCH_FLAGS = {"-m16", "-m32", "-m64", "-mx32", "-mbig-endian", "-mlittle-endian", "-EB", "-EL"}
_VALUE_FLAGS = {
    "-I", "-isystem", "-iquote", "-idirafter", "-include", "-imacros",
    "-isysroot", "--sysroot", "-D", "-U", "-x", "-std", "-B", "-F",
    "-iframework", "-resource-dir", "-mabi", "-mfloat-abi", "-mllvm",
    *_TARGET_VALUE_FLAGS,
}
# Additional ISA switches must not survive a CPU retarget as hidden capabilities.
# Keep source/ABI controls; reject other machine overrides rather than maintain
# an incomplete architecture-extension catalogue or silently discard build flags.
_ABI_MACHINE_OPTIONS = {
    "-mabi", "-mfloat-abi", "-mcmodel", "-mred-zone", "-mno-red-zone",
    "-mstackrealign", "-mstack-alignment", "-mstack-probe-size",
    "-mstack-arg-probe", "-mno-stack-arg-probe", "-mllvm",
}


def _forwarder(arg: str) -> bool:
    return arg in {"-Xclang", "-Xpreprocessor"} or arg.startswith("-Xarch_")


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
    original_flags: list[str] = field(default_factory=list)
    extra_cflags: list[str] = field(default_factory=list)
    requested_target_overrides: dict[str, Any] = field(default_factory=dict)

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
            elif arg in _VALUE_FLAGS or ("=" not in arg and _forwarder(arg)):
                next(args)
        if explicit in ("c", "c-header", "cpp-output"):
            return "c"
        if explicit in ("c++", "c++-header", "c++-cpp-output"):
            return "cpp"
        if explicit in ("objective-c", "objective-c-header", "objective-c-cpp-output"):
            return "objc"
        if explicit in ("objective-c++", "objective-c++-header", "objective-c++-cpp-output"):
            return "objcpp"
        if explicit not in (None, "none"):
            raise CPreprocessingError(f"Unsupported extraction language: {explicit}")
        if self.entry.suffix in (".mm", ".mii"):
            return "objcpp"
        if self.entry.suffix in (".m", ".mi"):
            return "objc"
        return "cpp" if driver_cpp or self.entry.suffix in (".cc", ".cpp", ".cxx", ".hpp", ".hxx", ".hh", ".ii") else "c"

    def provenance(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "entry": str(self.entry), "cwd": str(self.cwd),
            "compiler": self.compiler, "flags": self.flags, "requested_cpu": self.cpu.cpu_id,
            "language": self.language,
            "original_flags": self.original_flags,
            "extra_cflags": self.extra_cflags,
            "requested_target_overrides": self.requested_target_overrides,
            "production_equivalent": False,
            "limitations": "Active preprocessed source; standalone compiler evidence, not release/ThinLTO equivalence. Retention may add used/noinline.",
            "source_representation": "compiler-preprocessed text; locations are compiler-reported original source spans, not verbatim source",
        }


def _clean_flags(args: list[str], entry: Path, cwd: Path, *, compile_command: bool = False) -> list[str]:
    flags: list[str] = []
    language = input_language = None
    input_seen = False
    paired = {"-o", "-MF", "-MT", "-MQ", "-MJ", "--serialize-diagnostics"}
    takes_value = _VALUE_FLAGS | {"-Xclang", "-Xpreprocessor"}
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
        elif arg in takes_value or ("=" not in arg and _forwarder(arg)):
            value = next(it, None)
            if (value is None or value.startswith("@")
                    or (arg in _TARGET_VALUE_FLAGS and (not value or
                        (value.startswith("-") and arg != "-target-feature")))):
                raise ValueError(f"Missing or unsupported argument for {arg}")
            flags.extend((arg, value))
        elif arg.startswith("-Wp,"):
            for payload in arg[4:].split(","):
                if not payload:
                    raise ValueError("Empty argument in -Wp preprocessing options")
                flags.extend(("-Xpreprocessor", payload))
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


def _retarget_flags(flags: list[str]) -> tuple[list[str], list[str]]:
    """Remove target selectors in driver and forwarded option streams."""
    # Keep original token positions so removing forwarded selectors does not
    # reorder unrelated options (notably defines, includes and language flags).
    streams: dict[str, list[tuple[str, tuple[int, ...]]]] = {"": []}
    i = 0
    while i < len(flags):
        arg = flags[i]
        option, equals, value = arg.partition("=")
        if _forwarder(option):
            if equals:
                payload, positions = value, (i,)
            else:
                if i + 1 == len(flags):
                    raise ValueError(f"Missing argument for {arg}")
                payload, positions = flags[i + 1], (i, i + 1)
                i += 1
            streams.setdefault(option, []).append((payload, positions))
        else:
            streams[""].append((arg, (i,)))
            # A define/include value may itself look like a target option.
            if arg in _VALUE_FLAGS and arg not in _TARGET_VALUE_FLAGS:
                streams[""].append((flags[i + 1], (i + 1,)))
                i += 1
        i += 1
    removed: set[int] = set()
    for stream in streams.values():
        i = 0
        while i < len(stream):
            arg, positions = stream[i]
            option, equals, value = arg.partition("=")
            if option in _TARGET_VALUE_FLAGS:
                removed.update(positions)
                if equals:
                    if not value:
                        raise ValueError(f"Missing argument for {option}")
                else:
                    i += 1
                    if (i == len(stream) or not stream[i][0]
                            or (stream[i][0].startswith("-") and option != "-target-feature")):
                        raise ValueError(f"Missing argument for {option}")
                    removed.update(stream[i][1])
            elif arg in _TARGET_SWITCH_FLAGS:
                removed.update(positions)
            elif option.startswith("-m") and option not in _ABI_MACHINE_OPTIONS and not re.fullmatch(r"-m[\w-]+-version-min", option):
                raise ValueError(
                    f"Unsupported machine override {arg}: remove it for requested-CPU analysis; "
                    "explicit ISA feature switches can conflict with the requested CPU"
                )
            elif arg in _VALUE_FLAGS:
                i += 1
                if i == len(stream):
                    raise ValueError(f"Missing argument for {arg}")
            i += 1
    return ([arg for i, arg in enumerate(flags) if i not in removed],
            [arg for i, arg in enumerate(flags) if i in removed])


def _requested_target_flags(compiler: str, prof: CPUProfile) -> tuple[list[str], str]:
    option = f"-march={prof.llvm_mcpu}" if prof.isa == "x86_64" else f"-mcpu={prof.llvm_mcpu}"
    # Clang is also commonly installed as gcc/cc; do not infer GNU semantics
    # from those aliases. GNU cross compilers cannot change target via -target.
    if "clang" not in Path(compiler).name:
        version = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=10)
        if version.returncode:
            raise ValueError("Cannot identify build compiler")
        if "clang" not in version.stdout.lower():
            native = subprocess.run([compiler, "-dumpmachine"], capture_output=True, text=True, timeout=10)
            triple = native.stdout.strip()
            isa = triple.split("-", 1)[0]
            if native.returncode or isa not in {prof.isa, "arm64" if prof.isa == "aarch64" else "amd64"}:
                raise ValueError(f"Build compiler target {triple or 'unknown'} cannot select requested ISA {prof.isa}; use a matching cross compiler")
            return [option], triple
    return ["-target", prof.llvm_mtriple, option], prof.llvm_mtriple


@_context_errors
def resolve_c_context(source: str | Path, *, cpu=None, compile_commands=None,
                      translation_unit=None, extra_cflags=None) -> CContext:
    from .ir_asm_analyzer import _find_llvm_tool

    root = Path(source).resolve()
    prof = cpu if isinstance(cpu, CPUProfile) else resolve_cpu_profile(cpu)
    if not prof.llvm_mtriple or not prof.llvm_mcpu or prof.isa not in {"aarch64", "x86_64"}:
        raise ValueError(f"Missing or unsupported requested CPU target: {prof.cpu_id}")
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
        if not candidates:
            wanted = entry or root
            raise ValueError(f"{database.name} has no entry for {wanted.name}: it was recorded from a build that did "
                             "not compile this file (an incremental `bear -- make` overwrites the database). "
                             "Touch the sources and record it again, or select another translation unit")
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
        original_flags = argv[1:]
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
        cpp = entry.suffix in {".cc", ".cpp", ".cxx", ".mm"}
        compiler = _find_llvm_tool("clang++" if cpp else "clang")
        if not compiler:
            raise ValueError("C/C++ compiler unavailable")
        flags = ["-O3", "-gline-tables-only", "-I", str(entry.parent),
                 "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize", "-Rpass-analysis=loop-vectorize"]
        kind = "synthetic_standalone"
        original_flags = flags.copy()
    if not entry.is_file() or not cwd.is_dir():
        raise ValueError("Missing translation unit or build working directory")
    extra_flags = list(extra_cflags or [])
    flags.extend(_clean_flags(extra_flags, entry, cwd))
    flags, removed_flags = _retarget_flags(flags)
    target_flags, effective_triple = _requested_target_flags(compiler, prof)
    flags.extend(target_flags)
    context = CContext(entry, cwd, compiler, flags, kind, prof,
                       original_flags=original_flags, extra_cflags=extra_flags,
                       requested_target_overrides={
                           "triple": effective_triple, "mcpu": prof.llvm_mcpu, "isa": prof.isa,
                           "flags": target_flags, "removed_flags": removed_flags,
                       })
    if context.language in ("cpp", "objcpp") and kind == "synthetic_standalone" and not any(arg == "-std" or arg.startswith("-std=") for arg in flags):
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
