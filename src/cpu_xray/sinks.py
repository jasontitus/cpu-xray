"""Where a measured program's standard output goes."""
from __future__ import annotations

import tempfile
from typing import IO


def stdout_sink() -> IO[bytes]:
    """An anonymous regular scratch file for a measured program's stdout.

    Some programs do less work when stdout is `/dev/null`: GNU grep stops at the
    first match, as if `-q` were given. Profiling or timing such a run measures a
    shortcut, not the work the user runs. Pass this as `stdout=` and close it once
    the process has started (the child keeps its own descriptor); the file is
    deleted when the last descriptor closes.
    """
    return tempfile.TemporaryFile(prefix="cpu-xray-stdout-")
