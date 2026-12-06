#!/usr/bin/env python3
"""Tightly paired A/B CPU-time benchmark for noisy VMs.

Each pair runs base and candidate back to back (order alternates) on the same
input and records child user+sys CPU time; the per-pair log ratio cancels slow
host-contention drift. Reports median ratio, min-time ratio and a bootstrap CI.

usage: pbench.py PAIRS CPU base_bin cand_bin MODE ARGS... -- files...
  MODE c: compress with ARGS (e.g. -3); MODE d: decompress pre-made .zst files
"""
import math, random, resource, statistics, subprocess, sys

pairs, cpu, base, cand, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
sep = sys.argv.index("--")
args, files = sys.argv[6:sep], sys.argv[sep + 1:]


def cpu_time(binary, f):
    cmd = [binary, "-q", "-c", "-f", *args, f, "-o", "/dev/null"] if mode == "c" else \
          [binary, "-q", "-d", "-c", "-f", f, "-o", "/dev/null"]
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    subprocess.run(["taskset", "-c", cpu, *cmd], check=True)
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)


logs, bt, ct = [], [], []
for i in range(pairs):
    for f in files:
        if i % 2 == 0:
            b = cpu_time(base, f); c = cpu_time(cand, f)
        else:
            c = cpu_time(cand, f); b = cpu_time(base, f)
        logs.append(math.log(b / c)); bt.append(b); ct.append(c)
rng = random.Random(1)
draws = sorted(statistics.mean(rng.choice(logs) for _ in logs) for _ in range(5000))
lo, hi = math.exp(draws[125]), math.exp(draws[4874])
print(f"{mode} {' '.join(args)}: {len(logs)} pairs  speedup(geomean)={math.exp(statistics.mean(logs)):.4f} "
      f"[95% {lo:.4f}, {hi:.4f}]  median-pair={math.exp(statistics.median(logs)):.4f}  "
      f"sum-min base/cand={sum(sorted(bt)[:max(1, len(bt)//5)]):.3f}/{sum(sorted(ct)[:max(1, len(ct)//5)]):.3f}")
