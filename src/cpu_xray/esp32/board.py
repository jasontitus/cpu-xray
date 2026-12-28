"""Summarize UART captures against exact ELF identities, separately from QEMU."""
from collections import defaultdict
import math
import re

from cpu_xray.stats import t_interval_on_logs


def summarize(log, receipt):
    if ("XRAY_FAIL" in log or "panic'ed" in log or log.count("XRAY_PASS") != 1
            or log.count("XRAY_DONE") != 1 or log.count("XRAY_ELF") != 1):
        raise ValueError("Expected one complete, successful firmware run")
    match = re.search(r"XRAY_ELF (\w+) ([0-9a-f]{64})", log)
    if not match:
        raise ValueError("Missing target or firmware ELF digest")
    chip, digest = match.groups()
    build = next((m for m in receipt["machines"] + receipt.get("compile_only", [])
                  if m["target"] == chip and m["elf_sha256"] == digest), None)
    if not build:
        raise ValueError("UART capture does not match a build in this receipt")
    verified = re.search(r"XRAY_PASS checks=([0-9]+)", log)
    if (not verified or not match.end() < verified.start() < log.index("XRAY_DONE")
            or int(verified[1]) <= 0 or int(verified[1]) != build.get("firmware_checks", int(verified[1]))):
        raise ValueError("Incomplete or inconsistent on-device verification")
    body = log[verified.end():log.index("XRAY_DONE")]
    expected = {"q4_c/q4_opt", "s16_c/s16_opt"}
    if chip == "esp32s3":
        expected.add("s8_pie/q4_opt")
    if build.get("psram_rows_verified"):
        if "XRAY_PSRAM rows=128" not in body:
            raise ValueError("Missing PSRAM verification")
        expected.add("psram_s8/psram_q4")
    if receipt.get("sweep"):
        expected.update(("s16_c/u1", "s16_c/u2", "s16_c/u8"))
        if "xray_s16_u16" in build.get("kernel_sections", {}):
            expected.add("s16_c/u16")
    rounds = defaultdict(list)
    for line in body.splitlines():
        if "ABBA " not in line and "AAAA " not in line:
            continue
        row = re.search(r"(AAAA|ABBA) (\S+) n=1024 reps=(\d+) (\d+) (\d+) (\d+) (\d+)\s*$", line)
        if not row:
            raise ValueError(f"Malformed sample: {line}")
        kind, name = row[1], row[2]
        reps, a1, b1, b2, a2 = map(int, row.groups()[2:])
        if (reps != (1 if name == "psram_s8/psram_q4" else 16)
                or not all(0 < c < 2**32 for c in (a1, a2, b1, b2))):
            raise ValueError(f"Invalid cycle batch: {line}")
        rounds[name, kind].append(0.5 * math.log((a1 * a2) / (b1 * b2)))
    if set(rounds) != {(n, k) for n in expected for k in ("AAAA", "ABBA")} or any(
            len(v) != 9 for v in rounds.values()):
        raise ValueError("Missing or extra control or ABBA samples")
    results = {}
    # Family-wise correction over all controls and comparisons in this capture.
    confidence = 1 - 0.05 / len(rounds)
    for name in sorted(expected):
        control = t_interval_on_logs(rounds[name, "AAAA"], confidence)
        effect = t_interval_on_logs(rounds[name, "ABBA"], confidence)
        spread = max(1 - control["lower"], control["upper"] - 1)
        if not control["lower"] <= 1 <= control["upper"] or spread > 0.25:
            status = "unstable_control"
        elif effect["lower"] > 1 + spread:
            status = "fewer_cycles"
        elif effect["upper"] < 1 - spread:
            status = "more_cycles"
        else:
            status = "inconclusive"
        results[name] = {"control": control, "cycles": effect, "status": status}
    return {"target": chip, "elf_sha256": digest, "evidence": "user_supplied_uart",
            "comparisons": results}
