#ifndef CPU_XRAY_REGION_H
#define CPU_XRAY_REGION_H

/* Diagnostic boundaries: process-wide counters, including all threads and
 * counter-read overhead. Keep instrumented builds separate from acceptance.
 * Emit records to stdout for `cpu-xray measure-region -- ./workload ...`.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#include <sys/resource.h>
#endif

typedef struct {
    uint64_t wall_ns, cycles, instructions;
    int clock_ok, pmu_ok;
} cpu_xray_region_snapshot;

static inline void cpu_xray_region_clock(cpu_xray_region_snapshot *snapshot) {
    struct timespec now;
    snapshot->clock_ok = clock_gettime(CLOCK_MONOTONIC, &now) == 0;
    if (snapshot->clock_ok)
        snapshot->wall_ns = (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static inline void cpu_xray_region_counters(cpu_xray_region_snapshot *snapshot) {
#if defined(__APPLE__) && defined(RUSAGE_INFO_V4)
    struct rusage_info_v4 usage;
    memset(&usage, 0, sizeof(usage));
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&usage) == 0) {
        snapshot->cycles = usage.ri_cycles;
        snapshot->instructions = usage.ri_instructions;
        snapshot->pmu_ok = snapshot->cycles > 0 && snapshot->instructions > 0;
    }
#else
    (void)snapshot;
#endif
}

static inline cpu_xray_region_snapshot cpu_xray_region_begin(void) {
    cpu_xray_region_snapshot snapshot;
    memset(&snapshot, 0, sizeof(snapshot));
    cpu_xray_region_counters(&snapshot);
    cpu_xray_region_clock(&snapshot);
    return snapshot;
}

/* Returns 0 on an invalid interval or failed output, 1 after emitting a record.
 * bytes_per_operation may be zero; operations must be positive. Work is an
 * explicit caller attestation, not inferred from instrumentation.
 */
static inline int cpu_xray_region_end(cpu_xray_region_snapshot begin,
                                      uint64_t bytes_per_operation,
                                      uint64_t operations, FILE *output) {
    cpu_xray_region_snapshot end;
    memset(&end, 0, sizeof(end));
    cpu_xray_region_clock(&end);
    cpu_xray_region_counters(&end);
    if (!output || !operations || !begin.clock_ok || !end.clock_ok || end.wall_ns <= begin.wall_ns)
        return 0;
    int pmu = begin.pmu_ok && end.pmu_ok && end.cycles > begin.cycles &&
              end.instructions > begin.instructions;
    int written = fprintf(output,
        "{\"cpu_xray_region\":1,\"bytes_per_operation\":%" PRIu64
        ",\"operations\":%" PRIu64 ",\"wall_ns\":%" PRIu64 ",\"pmu_ok\":%s,",
        bytes_per_operation, operations, end.wall_ns - begin.wall_ns, pmu ? "true" : "false");
    if (written < 0) return 0;
    if (pmu) {
        return fprintf(output, "\"cycles\":%" PRIu64 ",\"instructions\":%" PRIu64 "}\n",
                       end.cycles - begin.cycles, end.instructions - begin.instructions) >= 0;
    }
    return fprintf(output, "\"cycles\":null,\"instructions\":null}\n") >= 0;
}
#endif
