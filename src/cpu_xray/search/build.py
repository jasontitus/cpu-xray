"""Build isolated release objects and validate native or user-mode guest runs."""
from __future__ import annotations

from pathlib import Path
import platform
import shutil
import subprocess

from cpu_xray.cpu_profiles import resolve_cpu_profile
from .plan import ROOT, digest, header, specialize


def call(args, cwd, timeout=60):
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise ValueError(f"{Path(args[0]).name} exited {p.returncode}: {p.stderr[:550]}")
    return p.stdout


def tools(emulate):
    names = ["clang", "llvm-size", "llvm-nm"]
    if emulate:
        names.append("ld.lld")
    missing = [n for n in names if not shutil.which(n)]
    if missing:
        raise ValueError("Missing " + ", ".join(missing))


def target(name=None):
    if name is None:
        arch = platform.machine().lower()
        if arch not in ("arm64", "aarch64", "x86_64", "amd64"):
            raise ValueError("Native search currently supports x86-64 and Arm64")
        return {"name": "native", "flags": ["-mcpu=native" if arch in ("arm64", "aarch64") else "-march=native"]}
    p = resolve_cpu_profile(name)
    arch = p.isa
    qemu = "qemu-" + arch
    if not shutil.which(qemu):
        raise ValueError(f"Missing {qemu} from QEMU user mode")
    # Model ISA codegen only. Use Linux syscalls even for an Apple CPU model.
    option = "-mcpu=" if arch == "aarch64" else "-march="
    cpu = "max,sve-max-vq=1" if arch == "aarch64" else "max"
    return {"name": p.cpu_id, "flags": ["-target", arch+"-linux-gnu", option+p.llvm_mcpu],
            "qemu": qemu, "cpu": cpu, "version": call([qemu, "--version"], ROOT).splitlines()[0]}


def footprint(work, obj):
    sizes = {}
    for line in call(["llvm-size", "-A", obj], work).splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].startswith((".", "__")) and fields[1].isdecimal():
            sizes[fields[0]] = sizes.get(fields[0], 0) + int(fields[1])
    text = sum(n for k, n in sizes.items() if k.startswith((".text", "__text")))
    if not text:
        raise ValueError(f"Missing code section in {obj}")
    if call(["llvm-nm", "-u", obj], work).strip():
        raise ValueError("Kernels must be self-contained with no external helpers")
    return {"text_bytes": text, "sections": sizes, "object_sha256": digest(work / obj)}


def compile_pair(work, t, spec, scratch, source, reference, max_text, sanitize):
    work.mkdir()
    (work / "plan.h").write_text(header(spec, scratch))
    (work / "kernel.c").write_text(source)
    (work / "reference.c").write_bytes(reference)
    flags = ["clang", *t["flags"], "-O3", "-std=c11", "-fno-stack-protector", "-ffreestanding"]
    call([*flags, "-c", "kernel.c", "-o", "k.o"], work)
    info = footprint(work, "k.o")
    info["source_sha256"] = digest(work / "kernel.c")
    if max_text is not None and info["text_bytes"] > max_text:
        return dict(info, status="over_text_budget")
    call([*flags, "-c", "reference.c", "-o", "r.o"], work)
    info["baseline"] = footprint(work, "r.o")
    if "qemu" in t:
        call([*flags, "-I.", "-static", "-nostdlib", "-fuse-ld=lld",
              ROOT / "guest.c", "k.o", "r.o", "-o", "guest"], work)
        info["binary_sha256"] = digest(work / "guest")
    else:
        bench = ["clang", "-O3", "-std=c11", "-I.", "-I", ROOT.parent / "native", ROOT / "bench.c"]
        call([*bench, "k.o", "r.o", "-o", "bench"], work)
        info["binary_sha256"] = digest(work / "bench")
        info["edge_checks"] = int(call(["./bench"], work))
        if sanitize:
            safeflags = ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
            call([*flags, *safeflags, "-c", "kernel.c", "-o", "safe-k.o"], work)
            call([*flags, *safeflags, "-c", "reference.c", "-o", "safe-r.o"], work)
            call([*bench, *safeflags, "safe-k.o", "safe-r.o", "-o", "safe"], work)
            if int(call(["./safe"], work)) != info["edge_checks"]:
                raise ValueError("Sanitized and release checks disagree")
            info["sanitized"] = True
    return dict(info, status="built")


def prepare(name, variant, work, t, spec, project, args):
    extra = variant["scratch"] * max(spec["train"] + spec["holdout"])
    row = dict(variant, scratch_bytes=extra)
    if args.max_scratch_bytes is not None and extra > args.max_scratch_bytes:
        return dict(row, status="over_scratch_budget")
    source = specialize((project / "kernel.c").read_text(), variant["defines"])
    try:
        row.update(compile_pair(work / name, t, spec, variant["scratch"], source,
                                (project / "reference.c").read_bytes(), args.max_text_bytes, True))
    except (ValueError, subprocess.TimeoutExpired) as exc:
        row.update(status="rejected", error=str(exc))
    return row


def trace_counts(lines, symbols, lengths):
    # No adjacent-PC deduplication. Every guest dispatch is one instruction.
    result = {}
    i = -1
    active = None
    for line in lines:
        if not line.startswith(b"Trace "):
            continue
        fields = line.split(b"/", 2)
        if len(fields) != 3:
            raise ValueError("Malformed QEMU trace")
        pc = int(fields[1], 16)
        if pc == symbols["end_trace"][0]:
            if active != "kernel" or i+1 != len(lengths):
                raise ValueError("Premature trace end")
            return result
        if pc == symbols["reference"][0]:
            if active == "reference" or i+1 == len(lengths):
                raise ValueError("Unexpected reference entry")
            i += 1
            active = "reference"
            counts = result[str(lengths[i])] = {"reference": 0, "kernel": 0}
        elif pc == symbols["kernel"][0]:
            if active != "reference":
                raise ValueError("Unexpected kernel entry")
            active = "kernel"
        if not active:
            raise ValueError("Missing reference entry")
        start, size = symbols[active]
        if not start <= pc < start + size:
            raise ValueError("Unexpected call order")
        counts[active] += 1
    raise ValueError("Incomplete trace")


def emulate(work, t, lengths):
    symbols = {}
    for line in call(["llvm-nm", "-S", "guest"], work).splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[2] in ("t", "T"):
            if fields[3] in ("reference", "kernel", "end_trace"):
                symbols[fields[3]] = tuple(int(v, 16) for v in fields[:2])
            elif fields[3] not in ("_start", "guest"):
                raise ValueError("Guest counts require leaf kernels")
    if len(symbols) != 3 or not all(s[1] for s in symbols.values()):
        raise ValueError("Missing kernel symbols")
    ranges = ",".join(f"{a:#x}+{s:#x}" for a, s in symbols.values())
    trace = work / "trace"
    try:
        call([t["qemu"], "-cpu", t["cpu"], "-one-insn-per-tb", "-d", "exec,nochain",
              "-dfilter", ranges, "-D", trace, "./guest"], work, 25)
        with trace.open("rb") as stream:
            return trace_counts(stream, symbols, lengths)
    finally:
        trace.unlink(missing_ok=True)
