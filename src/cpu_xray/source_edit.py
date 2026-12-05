"""Mode-preserving source replacement with optimistic concurrency checks.

The advisory lock serializes CPU X-Ray applications. Uncooperative editors do not
honor that lock: changes observed before replacement are rejected, but this is not
a filesystem compare-and-swap or a sandbox for candidate build commands.
"""
from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path
import stat
import tempfile


def source_digest(path: str | Path) -> str:
    path = Path(path)
    if path.is_symlink():
        return hashlib.sha256(b"symlink\0" + os.fsencode(os.readlink(path))).hexdigest()
    if path.is_dir():
        names = sorted(os.fsencode(child.name) for child in path.iterdir()
                       if child.name not in (".git", "__pycache__")
                       and not (child.name.startswith(".") and ".cpu-xray-" in child.name))
        return hashlib.sha256(b"directory\0" + b"\0".join(names)).hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source_snapshot(expected_files: dict[str, str]) -> None:
    for name, expected in expected_files.items():
        if source_digest(name) != expected:
            raise ValueError(f"Source input changed since evaluation began: {name}")


def apply_source_replacement(
    path: str | Path, *, expected_original: bytes, replacement: bytes,
    expected_files: dict[str, str] | None = None,
) -> None:
    """Replace a regular source file atomically, refusing observed intervening edits."""
    target = Path(path).absolute()
    # Keep a stable lock inode outside the source tree: locking the replaced
    # source inode would not serialize callers opening its replacement.
    lock_dir = Path(tempfile.gettempdir()) / f"cpu-xray-source-locks-{os.getuid()}"
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    key = hashlib.sha256(os.fsencode(target.resolve())).hexdigest()
    lock_path = lock_dir / key
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        before = target.lstat()
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"Cannot replace non-regular source file: {target}")
        if target.read_bytes() != expected_original:
            raise ValueError(f"Source changed since evaluation began: {target}")
        if expected_files:
            verify_source_snapshot(expected_files)
        fd, name = tempfile.mkstemp(prefix=f".{target.name}.cpu-xray-", dir=str(target.parent))
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(replacement)
                output.flush()
                os.fchmod(output.fileno(), stat.S_IMODE(before.st_mode))
                os.fsync(output.fileno())
            current = target.lstat()
            identity = lambda value: (value.st_dev, value.st_ino, value.st_size,
                                      value.st_mtime_ns, value.st_ctime_ns, value.st_mode)
            if identity(current) != identity(before) or target.read_bytes() != expected_original:
                raise ValueError(f"Source changed while preparing replacement: {target}")
            if expected_files:
                verify_source_snapshot(expected_files)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
