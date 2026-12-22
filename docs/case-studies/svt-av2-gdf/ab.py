import os, resource, subprocess, sys, statistics, time, math, random
# usage: ab.py N cpu base_cmd ||| new_cmd   (commands are shell strings)
n=int(sys.argv[1]); cpu=sys.argv[2]; cmds=" ".join(sys.argv[3:]).split("|||"); A,B=[c.strip() for c in cmds]
def run(c):
    r0=resource.getrusage(resource.RUSAGE_CHILDREN); t0=time.perf_counter()
    subprocess.run(f"taskset -c {cpu} {c}", shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    r1=resource.getrusage(resource.RUSAGE_CHILDREN)
    return (r1.ru_utime-r0.ru_utime)+(r1.ru_stime-r0.ru_stime), time.perf_counter()-t0
run(A); run(B)
ratios=[]; ta=[]; tb=[]
for i in range(n):
    a1=run(A); b1=run(B); b2=run(B); a2=run(A)   # ABBA
    ca=(a1[0]+a2[0])/2; cb=(b1[0]+b2[0])/2; ta.append(ca); tb.append(cb); ratios.append(ca/cb)
m=statistics.mean(ratios); s=statistics.stdev(ratios)/math.sqrt(n)
print(f"pairs={n} base_cpu_med={statistics.median(ta):.3f}s new_cpu_med={statistics.median(tb):.3f}s speedup mean={m:.4f}x  ~95%CI [{m-2*s:.4f}, {m+2*s:.4f}]  median={statistics.median(ratios):.4f}x")
