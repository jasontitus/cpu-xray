"""Standalone stdlib-only helper, executed by the target Python interpreter."""
import cProfile
import importlib.machinery
import json
import os
import runpy
import sys
import textwrap
import time
import tokenize
import types


def _identity(code):
    filename, line, name = code
    if not filename:
        filename = "~"
    elif filename == "profile" and line == 0:
        filename = "<profile>"
        if name != "profiler":
            name = "<target execution>"
    # Relative co_filename values may have been compiled after chdir; no cwd
    # observed here can establish their original absolute source identity.
    return {"file": filename, "line": line, "name": name}


def _cprofile_stats(profiler):
    # pstats/cProfile.snapshot_stats overwrites distinct code objects that
    # share a source identity. Aggregate them without losing exclusive CPU.
    def label(code):
        if isinstance(code, str):
            return "~", 0, code
        return code.co_filename, code.co_firstlineno, code.co_name

    entries = profiler.getstats()
    stats = {}
    for entry in entries:
        key = label(entry.code)
        row = stats.get(key)
        if row is None:
            row = stats[key] = [0, 0, 0.0, 0.0, {}]
        row[0] += entry.callcount - entry.reccallcount
        row[1] += entry.callcount
        row[2] += entry.inlinetime
        row[3] += entry.totaltime
    for entry in entries:
        caller = label(entry.code)
        for subentry in entry.calls or ():
            callee = stats.get(label(subentry.code))
            if callee is None:
                continue
            edge = callee[4].get(caller)
            if edge is None:
                edge = callee[4][caller] = [0, 0, 0.0, 0.0]
            edge[0] += subentry.callcount
            edge[1] += subentry.callcount - subentry.reccallcount
            edge[2] += subentry.inlinetime
            edge[3] += subentry.totaltime
    return stats


def _execute(mode, target, filename, namespace):
    if mode == "module":
        # CPython's own -m entry point retains __main__ and argv through shutdown.
        runpy._run_module_as_main(target, alter_argv=True)
    else:
        if mode == "script":
            with tokenize.open(filename) as source:
                code = compile(source.read(), filename, "exec")
        else:
            if sys.version_info >= (3, 14):
                target = textwrap.dedent(target)
            code = compile(target, "<string>", "exec")
        exec(code, namespace.__dict__)


def main():
    output, config = sys.argv[1:]
    config = json.loads(config)
    if sys.version_info < (3, 9):
        raise RuntimeError("Python profiling requires Python >= 3.9")
    cwd = os.getcwd()
    # CPython >=3.12 cProfile uses interpreter-wide monitoring; thread_time
    # cannot be combined across callbacks running on different threads.
    use_cprofile = sys.implementation.name == "cpython" and sys.version_info < (3, 12)
    if not use_cprofile:
        # Python 3.15 deprecates profile, but profiling.tracing has the same
        # thread scope as cProfile. Limit the exception to our own import.
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="^The profile module is deprecated",
                                    category=DeprecationWarning)
            import profile
    provenance = {"interpreter": sys.executable,
                  "python_version": ".".join(map(str, sys.version_info[:3])),
                  "implementation": sys.implementation.name, "backend": "cProfile" if use_cprofile else "profile",
                  "requested_argv": config["argv"], "requested_cwd": config["cwd"], "cwd": cwd}
    mode, target, args = config["mode"], config["target"], config["args"]
    safe_path = getattr(sys.flags, "safe_path", False) or sys.flags.isolated
    if not safe_path:
        sys.path[0] = (os.path.dirname(os.path.realpath(target)) if mode == "script"
                       else cwd if mode == "module" else "")
    sys.argv = ["-c" if mode == "code" else "-m" if mode == "module" else target] + args
    if hasattr(sys, "orig_argv"):
        sys.orig_argv = config["argv"]
    namespace = types.ModuleType("__main__")
    namespace.__package__ = None
    namespace.__spec__ = None
    namespace.__loader__ = importlib.machinery.BuiltinImporter
    filename = None
    if mode == "script":
        filename = os.path.abspath(target)
        namespace.__file__ = filename
        namespace.__cached__ = None
        namespace.__loader__ = importlib.machinery.SourceFileLoader("__main__", filename)
    sys.modules["__main__"] = namespace
    if use_cprofile:
        profiler = cProfile.Profile(timer=time.thread_time)
    else:
        # Public runcall installs sys.setprofile only on the calling thread.
        profiler = profile.Profile(timer=time.thread_time, bias=0)
    try:
        profiler.runcall(_execute, mode, target, filename, namespace)
    finally:
        if use_cprofile:
            stats = _cprofile_stats(profiler)
        else:
            profiler.create_stats()
            stats = profiler.stats
        rows = []
        for key, (primitive, calls, exclusive, inclusive, callers) in stats.items():
            row = _identity(key)
            row.update(primitive_calls=primitive, total_calls=calls,
                       exclusive_s=exclusive, inclusive_s=inclusive, callers=[])
            for caller, counts in callers.items():
                edge = _identity(caller)
                if use_cprofile:
                    nc, cc, tt, ct = counts
                else:
                    nc, cc, tt, ct = counts, None, None, None
                edge.update(primitive_calls=cc, total_calls=nc,
                            exclusive_s=tt, inclusive_s=ct)
                row["callers"].append(edge)
            rows.append(row)
        with open(output, "w", encoding="utf-8") as destination:
            json.dump({"version": 1, "timer": "time.thread_time", "rows": rows, "provenance": provenance},
                      destination, allow_nan=False)


if __name__ == "__main__":
    main()
