"""Run the IDF project under Espressif QEMU and count kernel instruction PCs."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


from . import MACHINES, SIZES

MARKER = "xray_marker"


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def symbols(elf, chip, sweep=False):
    # pyelftools is already required by ESP-IDF.
    from elftools.elf.elffile import ELFFile

    names = {MARKER, "ref_q4", "ref_s16", "xray_dot_q4_s8", "xray_dot_s16"}
    if sweep:
        names.update(("xray_s16_u1", "xray_s16_u2", "xray_s16_u8"))
    if chip == "esp32s3":
        names.update(("xray_q4_aligned", "ref_s8_pie"))
    found = {}
    libc = {}
    sections = {}
    with elf.open("rb") as stream:
        binary = ELFFile(stream)
        for sym in binary.get_section_by_name(".symtab").iter_symbols():
            if sym.name in {"memcpy", "memset", "memmove", "memchr", "strlen"}:
                index = sym["st_shndx"]
                section = binary.get_section(index).name if isinstance(index, int) else index
                libc[sym.name] = {"address": hex(sym["st_value"]), "section": section}
            if sweep and sym.name == "xray_s16_u16":
                names.add(sym.name)
            if sym.name not in names or sym["st_info"]["type"] != "STT_FUNC":
                continue
            section = binary.get_section(sym["st_shndx"])
            if sym.name.startswith("xray_") and sym.name != MARKER:
                sections[sym.name] = section.name
            start = sym["st_value"]
            offset = start - section["sh_addr"]
            code = section.data()[offset:offset + sym["st_size"]]
            if not code or len(code) != sym["st_size"] or sym.name in found:
                raise ValueError(f"Invalid ELF symbol {sym.name}")
            found[sym.name] = (start, code)
    if set(found) != names:
        raise ValueError(f"Missing benchmark symbols: {names - set(found)}")
    return found, libc, sections


def compare_code(build, hashes):
    desc = json.loads((build / "project_description.json").read_text())
    chip = desc["target"]
    if chip not in ("esp32c5", "esp32c6"):
        raise ValueError("Expected an ESP32-C5 or C6 build for comparison")
    funcs, libc, sections = symbols(build / desc["app_elf"], chip, "xray_s16_u1" in hashes)
    return {"target": chip, "libc_symbols": libc, "kernel_sections": sections,
            "elf_sha256": hashlib.sha256((build / desc["app_elf"]).read_bytes()).hexdigest(),
            "matches_c3": {
        name: hashlib.sha256(funcs[name][1]).hexdigest() == digest
        for name, digest in hashes.items()
    }}


def count_trace(lines, ranges):
    # One guest instruction per translation block. QEMU logs *dispatch*,
    # including retries after interrupts and Xtensa register-window traps.
    # These leaf loops have no branches to themselves or one-insn loops.
    owner = {pc: name for name, (start, size) in ranges.items()
             for pc in range(start, start + size)}
    previous = None
    windows = []
    calls = Counter()
    counts = Counter()
    collecting = False
    for line in lines:
        if not line.startswith("Trace "):
            continue
        pc = int(line.split("/")[1], 16)
        if previous == pc:
            continue
        previous = pc
        name = owner[pc]
        if pc == ranges[MARKER][0]:
            if collecting:
                for kernel in ranges.keys() - {MARKER}:
                    if calls[kernel] != 1:
                        raise ValueError(f"Expected one call to {kernel}, saw {calls[kernel]}")
                windows.append(dict(counts))
                if len(windows) == len(SIZES):
                    return windows
            counts.clear()
            calls.clear()
            collecting = True
        elif collecting and name != MARKER:
            counts[name] += 1
            if pc == ranges[name][0]:
                calls[name] += 1
    raise ValueError("Missing trace markers or truncated log")


def boot(work, chip, digest, ranges=None):
    uart = work / "uart.log"
    uart.unlink(missing_ok=True)
    # Same revision 0.3 eFuse defaults as ESP-IDF v6.0 qemu_ext.py.
    (work / "efuse.bin").write_bytes(bytes(38) + b"\x0c" + bytes(985))
    cmd = [MACHINES[chip], "-M", chip, "-display", "none", "-nic", "none",
           "-monitor", "none", "-serial", "file:uart.log", "-no-reboot",
           "-drive", "file=flash.bin,if=mtd,format=raw,snapshot=on",
           "-drive", "file=efuse.bin,if=none,format=raw,id=efuse",
           "-global", f"driver=nvram.{chip}.efuse,property=drive,value=efuse",
           "-global", f"driver=timer.{chip}.timg,property=wdt_disable,value=true"]
    done = "XRAY_DONE"
    if chip == "esp32s3":
        cmd += ["-m", "8M"]
    if ranges:
        filters = ",".join(f"{addr:#x}+{size:#x}" for addr, size in ranges.values())
        cmd += ["-accel", "tcg,one-insn-per-tb=on", "-d", "exec,nochain",
                "-dfilter", filters, "-D", "trace.log"]
        done = "XRAY_TRACED"
    deadline = time.monotonic() + 45
    with subprocess.Popen(cmd, cwd=work, stdin=subprocess.DEVNULL) as proc:
        try:
            while True:
                log = uart.read_text(errors="replace") if uart.exists() else ""
                if "XRAY_FAIL" in log or "panic'ed" in log:
                    raise RuntimeError(log[-2000:])
                if done in log:
                    break
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"QEMU failed to reach {done}\n{log[-2000:]}")
                time.sleep(0.02)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
    if f"XRAY_ELF {chip} {digest}" not in log:
        raise RuntimeError("Firmware and ELF hashes differ. Rebuild the IDF project.")
    if ranges:
        with (work / "trace.log").open() as trace:
            return count_trace(trace, ranges)
    match = re.search(r"XRAY_PASS checks=(\d+)", log)
    if not match:
        raise RuntimeError("Firmware did not confirm parity")
    rows = re.search(r"XRAY_PSRAM rows=(\d+)", log)
    return int(match.group(1)), int(rows.group(1)) if rows else 0


def measure(build, sweep=False):
    desc = json.loads((build / "project_description.json").read_text())
    chip = desc["target"]
    if chip not in MACHINES:
        raise ValueError("Only C3 and S3 have supported QEMU machines here")
    elf = build / desc["app_elf"]
    funcs, libc, sections = symbols(elf, chip, sweep)
    digest = hashlib.sha256(elf.read_bytes()).hexdigest()
    ranges = {name: (addr, len(code)) for name, (addr, code) in funcs.items()}
    config = json.loads((build / "config/sdkconfig.json").read_text())
    commands = json.loads((build / "compile_commands.json").read_text())
    upstream = next((Path(c["file"]) for c in commands
                     if c["file"].endswith("/dsps_dotprod_s16_ansi.c")), None)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        subprocess.run([sys.executable, "-m", "esptool", "--chip", chip, "merge-bin",
                        "--output", work / "flash.bin", "--pad-to-size",
                        config["ESPTOOLPY_FLASHSIZE"], "@flash_args"],
                       cwd=build, check=True, stdout=sys.stderr)
        checks, rows = boot(work, chip, digest)
        if chip == "esp32s3" and config.get("SPIRAM") and rows != 128:
            raise RuntimeError("Missing PSRAM comparison")
        windows = boot(work, chip, digest, ranges)
        if windows != boot(work, chip, digest, ranges):
            raise RuntimeError("QEMU instruction counts changed across runs")
    return {
        "target": chip, "idf": desc["git_revision"], "elf_sha256": digest,
        "libc_symbols": libc, "kernel_sections": sections,
        "toolchain_flags": (build / "toolchain/cflags").read_text().splitlines(),
        "compiler": output(desc["c_compiler"], "--version").splitlines()[0],
        "qemu": output(MACHINES[chip], "--version").splitlines()[0],
        "firmware_sha256": hashlib.sha256((build / desc["app_bin"]).read_bytes()).hexdigest(),
        "esp_dsp_source_sha256": hashlib.sha256(upstream.read_bytes()).hexdigest() if upstream else None,
        "firmware_checks": checks,
        "psram_rows_verified": rows,
        "symbol_sha256": {k: hashlib.sha256(code).hexdigest()
                          for k, (_, code) in funcs.items() if k != MARKER},
        "symbol_bytes": {k: size for k, (_, size) in ranges.items() if k != MARKER},
        "guest_instructions_by_length": dict(zip(map(str, SIZES), windows)),
    }
