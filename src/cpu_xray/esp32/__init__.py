"""ESP-IDF kernel lab. Cross-compilers and pyelftools are optional for native users."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

SIZES = (32, 256, 1024)
MACHINES = {"esp32c3": "qemu-system-riscv32", "esp32s3": "qemu-system-xtensa"}


def register(sub):
    parser = sub.add_parser("esp32", help="Check, build and compare native ESP-IDF kernels")
    commands = parser.add_subparsers(dest="action", required=True)
    for name, help_text in [
        ("init", "Copy the editable IDF benchmark to a new directory"),
        ("check", "Check C kernels with host Clang and sanitizers"),
        ("run", "Build firmware, verify it and measure guest instructions"),
        ("report", "Read a saved measurement without IDF"),
        ("board", "Analyze a physical board UART log against a saved measurement"),
    ]:
        p = commands.add_parser(name, help=help_text)
        p.set_defaults(func=command)
        if name in ("report", "board"):
            p.add_argument("receipt", type=Path)
            if name == "board":
                p.add_argument("uart", type=Path)
        else:
            p.add_argument("project", nargs="?", type=Path, default=Path("xray-esp32"))
        if name in ("check", "run"):
            p.add_argument("--sweep", action="store_true", help="Also verify DSP unroll widths 1, 2, 8 and 16")
            p.add_argument("--dsp-width", type=int, choices=(1, 2, 4, 8, 16), default=4,
                           help="Unroll width of the public DSP function outside sweeps")
        if name == "run":
            p.add_argument("--target", action="append", choices=(*MACHINES, "esp32c5", "esp32c6"),
                           help="Repeat for multiple builds. Defaults to C3 and S3. C5/C6 imply a C3 comparison.")
            p.add_argument("--esp-dsp", type=Path, help="Optional local esp-dsp checkout for the ANSI baseline")
            p.add_argument("--iram", action="store_true", help="Place candidate code in internal instruction RAM")
            p.add_argument("--psram", action="store_true", help="Include an S3 quad PSRAM build")
            p.add_argument("--out-json", type=Path, help="Defaults to PROJECT/build/results.json")
        if name == "report":
            p.add_argument("--max-dsp-bytes", type=int,
                           help="Shortlist DSP loops by guest instructions under a code size limit")
        if name in ("run", "report"):
            p.add_argument("--json", action="store_true", help="Print the complete receipt")


def build_project(project, chip, psram, args):
    build = project / "build" / ("s3-psram" if psram else chip)
    if args.iram:
        build = build.with_name(build.name + "-iram")
    settings = {
        "IDF_TARGET": chip, "SDKCONFIG": str(build / "sdkconfig"),
        "SDKCONFIG_DEFAULTS": "sdkconfig.defaults" + (";sdkconfig.psram" if psram else ""),
        "ESP_DSP_PATH": str(args.esp_dsp.resolve()) if args.esp_dsp else "",
        "XRAY_IRAM": "ON" if args.iram else "OFF",
        "XRAY_DSP_WIDTH": str(args.dsp_width),
        "XRAY_SWEEP": "ON" if args.sweep else "OFF",
    }
    # IDF's -D path forces CMake reconfiguration. Reuse Ninja dependency
    # tracking when the configuration matches, including source-only edits.
    cache = build / "CMakeCache.txt"
    previous = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            key, _, value = line.partition("=")
            previous[key.partition(":")[0]] = value
    if (build / "build.ninja").exists() and all(previous.get(k) == v for k, v in settings.items()):
        cmd = ["cmake", "--build", str(build)]
    else:
        cmd = ["idf.py", "-B", str(build)]
        for name, value in settings.items():
            cmd += ["-D", f"{name}={value}"]
        cmd.append("build")
    build.mkdir(parents=True, exist_ok=True)
    log = build / "xray-build.log"
    print(f"Building {build.name} (log: {log})", file=sys.stderr)
    with log.open("w") as stream:
        if subprocess.run(cmd, cwd=project, stdout=stream, stderr=subprocess.STDOUT).returncode:
            raise RuntimeError(f"Build failed. See {log}\n" + log.read_text(errors="replace")[-1200:])
    return build


def shortlist(machine, budget):
    """Screen by size and work, leaving timing and deployment to hardware tests."""
    if budget <= 0:
        raise ValueError("The DSP code budget must be positive")
    sizes = machine["symbol_bytes"]
    names = [n for n in ("xray_s16_u1", "xray_s16_u2", "xray_dot_s16", "xray_s16_u8", "xray_s16_u16")
             if n in sizes and sizes[n] <= budget]
    return {length: min(names, key=lambda n: (counts[n], sizes[n]), default=None)
            for length, counts in machine["guest_instructions_by_length"].items()}


def render(receipt):
    lines = ["QEMU guest instructions per call. Hardware speed is unverified.",
             "Target     Kernel                 32     256    1024   Code B   vs ref @1024"]
    for m in receipt["machines"]:
        sizes = m["symbol_bytes"]
        counts = m["guest_instructions_by_length"]
        chip = m["target"] + ("+RAM" if m["psram_rows_verified"] else "")
        if m.get("kernel_placement") == "iram":
            lines.append("  Candidate code in IRAM")
        rows = [("ref_q4", "ref_q4"), ("xray_dot_q4_s8", "ref_q4")]
        if "ref_s8_pie" in sizes:
            rows.append(("ref_s8_pie", None))
        rows += [(n, "ref_s16") for n in ("ref_s16", "xray_s16_u1", "xray_s16_u2",
                                        "xray_dot_s16", "xray_s16_u8", "xray_s16_u16") if n in sizes]
        for name, ref in rows:
            symbols = [name]
            if name == "xray_dot_q4_s8" and "xray_q4_aligned" in sizes:
                symbols.append("xray_q4_aligned")
            values = [sum(counts[str(n)][k] for k in symbols) for n in SIZES]
            code = sum(sizes[k] for k in symbols)
            delta = f"{values[-1]/counts['1024'][ref]-1:+.1%}" if ref and name != ref else "—"
            lines.append(f"{chip:<12} {name:<17} " + " ".join(f"{v:7}" for v in values)
                         + f" {code:7}    {delta}")
        lines.append(f"  Firmware checks {m['firmware_checks']}, PSRAM rows {m['psram_rows_verified']}")
        if "dsp_shortlist" in m:
            widths = {"xray_dot_s16": m.get("dsp_width", 4), **{f"xray_s16_u{v}": v for v in (1,2,8,16)}}
            picks = ", ".join(f"{n}: " + (f"-DXRAY_DSP_WIDTH={widths[w]}" if w else "none fit")
                              for n in SIZES for w in [m["dsp_shortlist"][str(n)]])
            lines.append(f"  DSP shortlist under {receipt['max_dsp_bytes']} bytes (inclusive): {picks}")
    for m in receipt.get("compile_only", []):
        matched = all(m["matches_c3"].values())
        lines.append(f"{m['target']} compile only, C3 kernel bytes match: {matched}")
    return "\n".join(lines)


def run(args, project, host):
    from .measure import compare_code, measure

    targets = list(dict.fromkeys(args.target or MACHINES))
    if args.psram and "esp32s3" not in targets:
        targets.append("esp32s3")
    if any(t not in MACHINES for t in targets) and "esp32c3" not in targets:
        targets.insert(0, "esp32c3")
    if args.esp_dsp and not (args.esp_dsp / "modules/dotprod/fixed/dsps_dotprod_s16_ansi.c").is_file():
        raise ValueError("--esp-dsp requires an esp-dsp checkout")
    tools = ["idf.py", "cmake", "ninja"] + [MACHINES[t] for t in targets if t in MACHINES]
    missing = [t for t in tools if not shutil.which(t)]
    if missing:
        raise ValueError("Export ESP-IDF with the Espressif QEMU tools. Missing " + ", ".join(missing))
    try:
        import elftools
        import esptool
    except ImportError as e:
        raise ValueError("Run python -m cpu_xray in the exported ESP-IDF Python environment") from e
    report = {"schema": "cpu-xray.esp32.v1", "evidence": "emulated_guest_instructions",
              "sweep": args.sweep, "host": host, "machines": [], "compile_only": []}
    builds = {t: build_project(project, t, False, args) for t in targets}
    for t, build in builds.items():
        if t in MACHINES:
            report["machines"].append(measure(build, args.sweep))
    if args.psram:
        extra = measure(build_project(project, "esp32s3", True, args), args.sweep)
        if extra["psram_rows_verified"] != 128:
            raise ValueError("PSRAM verification missing. Check the build's sdkconfig.")
        report["machines"].append(extra)
    for t, build in builds.items():
        if t not in MACHINES:
            c3 = next(m for m in report["machines"] if m["target"] == "esp32c3")
            report["compile_only"].append(compare_code(build, c3["symbol_sha256"]))
    for row in report["machines"] + report["compile_only"]:
        sections = row["kernel_sections"]
        if args.iram and not all(s.startswith(".iram") for s in sections.values()):
            raise RuntimeError("Requested IRAM placement was not present in the linked ELF")
        row["kernel_placement"] = "iram" if all(s.startswith(".iram") for s in sections.values()) else "flash"
        row["dsp_width"] = args.dsp_width
    path = args.out_json or project / ("build/iram-results.json" if args.iram else "build/results.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Saved {path}", file=sys.stderr)
    return report


def command(args):
    try:
        return _command(args)
    except (KeyError, TypeError, ZeroDivisionError, IndexError) as e:
        raise ValueError(f"Incomplete ESP32 build or malformed measurement: {e}") from e


def _command(args):
    if args.action in ("report", "board"):
        report = json.loads(args.receipt.read_text())
        if not isinstance(report, dict) or report.get("schema") != "cpu-xray.esp32.v1":
            raise ValueError("Expected an ESP32 receipt created by 'esp32 run'")
        if args.action == "board":
            from .board import summarize
            print(json.dumps(summarize(args.uart.read_text(errors="replace"), report), indent=2))
            return 0
        if args.max_dsp_bytes is not None:
            report["max_dsp_bytes"] = args.max_dsp_bytes
            for m in report["machines"]:
                m["dsp_shortlist"] = shortlist(m, args.max_dsp_bytes)
    else:
        from .host_check import TEMPLATE, verify

        project = args.project.resolve()
        if args.action == "init" or not project.exists():
            shutil.copytree(TEMPLATE, project)
            (project / ".gitignore").write_text("build/\nsdkconfig\nsdkconfig.old\ndependencies.lock\n")
            print(f"Created {project}", file=sys.stderr)
        if args.action == "init":
            return 0
        if not (project / "components/xray_kernels/kernels.c").is_file():
            raise ValueError("Expected an ESP32 benchmark directory created by 'esp32 init'")
        if not shutil.which("clang"):
            raise ValueError("Install Clang with AddressSanitizer and UndefinedBehaviorSanitizer for host checks")
        if args.sweep and args.dsp_width != 4:
            raise ValueError("Use the default width for --sweep, then select --dsp-width in a separate run")
        header = project / "components/xray_kernels/xray_kernels.h"
        if (args.dsp_width != 4 or getattr(args, "iram", False)) and "XRAY_HAS_U16" not in header.read_text():
            raise ValueError("This project predates placement and width settings. Initialize a new benchmark.")
        verdict = verify(project, args.sweep, args.dsp_width)
        if not verdict.ok:
            raise RuntimeError(verdict.bug_category + " " + verdict.diagnostic_summary)
        print(verdict.diagnostic_summary, file=sys.stderr)
        if args.action == "check":
            return 0
        report = run(args, project, {"edge_cases": verdict.cases_passed,
                                    "seeded_inputs": verdict.capacity_provenance["seeded_inputs"]})
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 0
