"""Disposable project copies retaining local Cargo/source dependency topology.

This is filesystem isolation for ordinary builds, not a sandbox for arbitrary
commands. Build commands must not deliberately write to absolute original paths.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
import re
import shutil

from .source_edit import source_digest


_SOURCE_SUFFIXES = {".toml", ".rs", ".c", ".h", ".hh", ".cpp", ".hpp", ".cc", ".cxx",
                    ".hxx", ".inc", ".m", ".mm", ".s", ".S", ".go", ".mod", ".sum",
                    ".zig", ".zon", ".metal", ".lock", ".py", ".sh", ".cmake", ".mk"}
_SOURCE_NAMES = {"Makefile", "makefile", "CMakeLists.txt", "config",
                 "go.mod", "go.sum", "go.work", "build.zig", "build.zig.zon"}
_BUILD_SUFFIXES = {".o", ".obj", ".pch", ".gch", ".a", ".lib", ".so", ".dylib",
                   ".dll", ".rlib", ".rmeta", ".bc", ".d"}


class ProjectCopy:
    """Mirror project and declared local dependencies under a temporary root."""

    def __init__(self, project: Path, destination: Path):
        self.original = project.resolve()
        self.destination = destination.resolve()
        self.roots: list[Path] = []
        self.snapshot: dict[str, str] = {}
        self.output_roots: set[Path] = set()
        self.cargo_target: Path | None = None
        root = self.original
        # Cargo discovers enclosing workspaces even when invoked in a member.
        for parent in (self.original, *self.original.parents):
            manifest = parent / "Cargo.toml"
            if manifest.is_file() and re.search(r"(?m)^\s*\[workspace(?:\]|\.)", manifest.read_text(encoding="utf-8")):
                root = parent
                break
            if (parent / ".git").exists():
                break
        self._copy(root)
        self.workspace = root
        self.cargo_target = None
        # Cargo also inherits configuration above the workspace, independently
        # of where it found Cargo.toml.
        for parent in reversed((self.original, *self.original.parents)):
            for name in ("config.toml", "config"):
                config = parent / ".cargo" / name
                if config.is_file():
                    self._copy(config)
                    self.rewrite_source(config, config.read_bytes().decode("utf-8"))
        self.cwd = self.path(self.original)

    def path(self, source: Path) -> Path:
        source = source.resolve()
        return self.destination / source.relative_to(source.anchor)

    def _copy(self, root: Path) -> None:
        root = root.resolve()
        if any(root == known or known in root.parents for known in self.roots) and self.path(root).exists():
            return
        if root == self.destination or root in self.destination.parents:
            raise ValueError("Project copy destination must be outside the copied source tree")
        previous = tuple(self.roots)
        self.roots.append(root)
        target = self.path(root)
        if root.is_dir():
            if (root / "CMakeCache.txt").is_file():
                raise ValueError(f"Cannot reuse an in-source CMake cache: {root}; configure a clean out-of-source build")
            def ignore(directory, names):
                if str(directory) not in self.snapshot:
                    self.snapshot[str(directory)] = source_digest(directory)
                omitted = {name for name in names if name in (".git", "__pycache__")}
                omitted.update(name for name in names if Path(name).suffix in _BUILD_SUFFIXES
                               or (Path(directory) / name / "CMakeCache.txt").is_file())
                if ((Path(directory) / "Cargo.toml").is_file()
                        and (Path(directory) / "target/CACHEDIR.TAG").is_file()):
                    omitted.add("target")
                omitted.update(name for name in names if any(
                    Path(directory) / name == known or known in (Path(directory) / name).parents
                    for known in previous))
                return omitted
            shutil.copytree(root, target, dirs_exist_ok=True, ignore=ignore, symlinks=True)

            def source_files():
                for directory, directories, files in os.walk(root):
                    omitted = ignore(directory, directories + files)
                    directories[:] = [name for name in directories if name not in omitted]
                    for name in directories[:]:
                        if (Path(directory) / name).is_symlink():
                            directories.remove(name)
                            yield Path(directory) / name
                    for name in files:
                        if name not in omitted:
                            yield Path(directory) / name
            sources = source_files()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root, target)
            sources = iter((root,))
        for source in sources:
            if source.is_symlink():
                self.snapshot[str(source)] = source_digest(source)
                resolved = source.resolve()
                self._copy(resolved)
                link = self.destination / source.relative_to(source.anchor)
                link.unlink()
                link.symlink_to(self.path(resolved), target_is_directory=resolved.is_dir())
                continue
            if source.suffix not in _SOURCE_SUFFIXES and source.name not in _SOURCE_NAMES and source != root:
                continue
            copied = self.path(source)
            self.snapshot[str(source)] = source_digest(copied)
            if source.suffix not in (".toml", ".rs", ".c", ".h", ".hh", ".cpp", ".hpp", ".cc", ".cxx", ".hxx", ".inc", ".m", ".mm") and source.name != "config":
                continue
            text = copied.read_bytes().decode("utf-8")
            relocated = self.rewrite_source(source, text)
            if relocated != text:
                copied.write_bytes(relocated.encode("utf-8"))

    def rewrite_source(self, source: Path, text: str) -> str:
        """Relocate dependencies even when the caller has just spliced new text."""
        if source.name == "Cargo.toml":
            references = [(m.start(1), m.end(1), m.group(1)) for m in
                          re.finditer(r"\bpath\s*=\s*[\"']([^\"']+)[\"']", text)]
            for members in re.finditer(r"\b(?:members|default-members)\s*=\s*\[([^\]]*)\]", text, re.S):
                references.extend((members.start(1) + m.start(1), members.start(1) + m.end(1), m.group(1))
                                  for m in re.finditer(r"[\"']([^\"']+)[\"']", members.group(1)))
        elif source.suffix == ".rs":
            references = []
            for match in re.finditer(r'\bpath\s*=\s*"([^"\n]+)"|\binclude(?:_str|_bytes)?!\s*\(\s*"([^"\n]+)"', text):
                group = 1 if match.group(1) is not None else 2
                references.append((*match.span(group), match.group(group)))
        else:
            references = [(m.start(1), m.end(1), m.group(1)) for m in
                          re.finditer(r'(?m)^\s*#\s*(?:include|import)\s*"([^"\n]+)"', text)]
        edits = []
        for start, end, reference in references:
            dependency = source.parent / reference
            matches = glob.glob(str(dependency))
            for match in matches:
                self._copy(Path(match))
                resolved = Path(match).resolve()
                if resolved.is_file() and str(resolved) not in self.snapshot:
                    self.snapshot[str(resolved)] = source_digest(self.path(resolved))
            if Path(reference).is_absolute() and matches:
                edits.append((start, end, str(self.path(dependency))))
        if edits:
            pieces = []
            offset = 0
            for start, end, replacement in sorted(edits):
                pieces.extend((text[offset:start], replacement))
                offset = end
            pieces.append(text[offset:])
            text = "".join(pieces)
        if source.parent.name == ".cargo" and source.name in ("config", "config.toml"):
            def relocate_target(match):
                path = Path(match.group(2))
                path = (source.parent.parent / path).resolve()
                self.cargo_target = path
                self.output_roots.add(path)
                return match.group(1) + str(self.path(path)) + match.group(3)
            text = re.sub(r"""(?m)^(\s*target-dir\s*=\s*["'])([^"'\n]+)(["'])""", relocate_target, text)
        return text

    def environment(self) -> dict[str, str]:
        """Relocate ordinary inherited path settings, especially Cargo outputs."""
        result = dict(os.environ)
        for name, value in result.items():
            parts = value.split(os.pathsep)
            result[name] = os.pathsep.join(self.command([part])[0] if Path(part).is_absolute() else part
                                          for part in parts)
        configured = os.environ.get("CARGO_TARGET_DIR") or os.environ.get("CARGO_BUILD_TARGET_DIR")
        target = (self.original / configured).resolve() if configured else (self.cargo_target or self.workspace / "target")
        self.output_roots.add(target)
        result["CARGO_TARGET_DIR"] = str(self.path(target))
        if "CARGO_BUILD_TARGET_DIR" in result:
            result["CARGO_BUILD_TARGET_DIR"] = result["CARGO_TARGET_DIR"]
        result["PWD"] = str(self.cwd)
        return result

    def _resolve_in_roots(self, path: Path) -> Path | None:
        """Match absolute paths after symlink & `..` resolution without hijacking external host binaries."""
        if not path.is_absolute():
            return None
        resolved = path.resolve()
        dir_roots = [r for r in (*self.roots, *self.output_roots) if not r.is_file()]
        if any(resolved == root or root in resolved.parents for root in dir_roots):
            return resolved
        norm_lexical = Path(os.path.normpath(str(path)))
        norm_parent = (path.parent.resolve() / path.name) if path.name and path.name not in (".", "..") else norm_lexical
        file_roots = [r for r in self.roots if r.is_file()]
        for root in file_roots:
            if resolved == root and (norm_lexical == root or norm_parent == root):
                return resolved
        return None

    def command(self, argv: list[str]) -> list[str]:
        """Relocate absolute project paths, including --option=/absolute/path."""
        result = []
        for token in argv:
            prefix, separator, value = token.partition("=")
            candidate = value if separator else token
            matched = self._resolve_in_roots(Path(candidate))
            if matched is not None:
                candidate = str(self.path(matched))
                token = prefix + separator + candidate if separator else candidate
            result.append(token)
        if result and not Path(result[0]).is_absolute() and (self.original / result[0]).is_file():
            result[0] = str(self.path(self.original / result[0]))
        return result

    def candidate_command(self, argv: list[str], *, require_built: bool = True) -> list[str]:
        """Resolve only an executable inside this copy, never a PATH fallback."""
        if not argv:
            raise ValueError("Candidate benchmark command is empty")
        result = self.command(argv)
        executable = Path(result[0])
        if not executable.is_absolute():
            executable = self.cwd / executable
        executable = executable.resolve()
        if self.destination not in executable.parents or (require_built and not executable.is_file()):
            raise ValueError(f"Candidate benchmark is not a built executable in the project copy: {argv[0]}")
        result[0] = str(executable)
        return result


def baseline_command(argv: list[str], original_cwd: Path) -> list[str]:
    """Resolve the baseline before cwd relocation or any candidate build."""
    if not argv:
        raise ValueError("Baseline benchmark command is empty")
    result = list(argv)
    executable = original_cwd / result[0]
    if not executable.is_file() and not Path(result[0]).is_absolute() and os.sep not in result[0]:
        resolved = shutil.which(result[0])
        if resolved:
            executable = Path(resolved)
    if not executable.is_file():
        raise ValueError(f"Baseline benchmark executable does not exist: {argv[0]}")
    result[0] = str(executable.resolve())
    return result
