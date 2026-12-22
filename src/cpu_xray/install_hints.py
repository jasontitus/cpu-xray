"""Install commands for optional tools, matched to the running Linux distribution."""
from __future__ import annotations

from pathlib import Path

_PACMAN = {"perf": "perf", "valgrind": "valgrind", "strace": "strace"}
_DNF = {"perf": "perf", "valgrind": "valgrind", "strace": "strace"}
_APT = {"perf": "linux-tools-$(uname -r)", "valgrind": "valgrind", "strace": "strace"}


def _distribution_ids(os_release: Path = Path("/etc/os-release")) -> set[str]:
    ids: set[str] = set()
    try:
        for line in os_release.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key in ("ID", "ID_LIKE"):
                ids.update(value.strip().strip("\"'").lower().split())
    except (OSError, UnicodeDecodeError):
        pass
    return ids


def install_command(tool: str) -> str:
    """The install command for `tool`; the apt form when the distribution is unknown."""
    ids = _distribution_ids()
    if "arch" in ids:
        return f"pacman -S {_PACMAN[tool]}"
    if ids & {"fedora", "rhel", "centos"}:
        return f"dnf install {_DNF[tool]}"
    if tool == "perf" and "debian" in ids and "ubuntu" not in ids:
        return "apt install linux-perf"
    if ids and not ids & {"debian", "ubuntu"}:
        return f"install the {tool} package"
    return f"apt install {_APT[tool]}"
