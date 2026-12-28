// This driver stays in a separate translation unit. No LTO or inlining of
// the measured function, and the same call, clock and sink overhead on both arms.
#define _GNU_SOURCE
#include "fixture.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <sched.h>
static int counters[4];
static void open_counters(void)
{
    unsigned events[] = {PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS,
                         PERF_COUNT_HW_CACHE_MISSES, PERF_COUNT_HW_BRANCH_MISSES};
    for (unsigned i = 0; i < 4; ++i) {
        struct perf_event_attr attr = {0};
        attr.size = sizeof(attr);
        attr.type = PERF_TYPE_HARDWARE;
        attr.config = events[i];
        attr.exclude_kernel = attr.exclude_hv = 1;
        attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        counters[i] = syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
    }
}
#elif defined(__APPLE__)
#include "cpu_xray_region.h"
static void open_counters(void) {}
#else
static void open_counters(void) {}
#endif

typedef struct { uint64_t count, enabled, running; } reading;
static void snapshot(reading out[4])
{
    memset(out, 0, 4 * sizeof(reading));
#if defined(__linux__)
    for (unsigned i = 0; i < 4; ++i) {
        if (counters[i] >= 0 && read(counters[i], out+i, sizeof(reading)) != sizeof(reading))
            out[i].enabled = 0;
    }
#elif defined(__APPLE__)
    cpu_xray_region_snapshot sample = {0};
    cpu_xray_region_counters(&sample);
    if (sample.pmu_ok) {
        out[0] = (reading){sample.cycles, sample.cycles, sample.cycles};
        out[1] = (reading){sample.instructions, sample.cycles, sample.cycles};
    }
#endif
}

static uint64_t ns(clockid_t clock)
{
    struct timespec ts;
    if (clock_gettime(clock, &ts) != 0) exit(3);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

typedef struct {
    unsigned n, size_a, size_b, offset, param;
    uint8_t *a, *b, *scratch;
    uint32_t gold;
} data;

static uint8_t *buffer(unsigned bytes)
{
    void *p;
    if (posix_memalign(&p, 64, bytes ? bytes : 1) != 0) exit(3);
    return p;
}

static data make(unsigned n, unsigned offset, unsigned param, unsigned seed, unsigned mode)
{
    data d = {n, n/TILE*A_BYTES + offset, n/TILE*B_BYTES + offset, offset, param};
    d.a = buffer(d.size_a);
    d.b = buffer(d.size_b);
    d.scratch = SCRATCH ? buffer(n*SCRATCH) : NULL;
    if (mode == 0) {
        fill(d.a, d.size_a, seed);
        fill(d.b, d.size_b, seed + 6789);
    } else {
        memset(d.a, mode == 1 ? 0 : 255, d.size_a);
        memset(d.b, mode == 3 ? 127 : 128, d.size_b);
        if (mode == 4) {
            for (unsigned i = 0; i < d.size_a; ++i) d.a[i] = (i & 1) ? 128 : 0;
            for (unsigned i = 0; i < d.size_b; ++i) d.b[i] = (i & 1) ? 128 : 0;
        }
    }
    d.gold = reference(d.a+offset, d.b+offset, n, param, NULL);
    return d;
}

static void release(data *d)
{
    free(d->a);
    free(d->b);
    free(d->scratch);
}

static void verify(data *d)
{
    uint8_t *a = buffer(d->size_a), *b = buffer(d->size_b);
    memcpy(a, d->a, d->size_a);
    memcpy(b, d->b, d->size_b);
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (SCRATCH) memset(d->scratch, attempt ? 0xaa : 0x55, d->n * SCRATCH);
        uint32_t result = kernel(d->a+d->offset, d->b+d->offset, d->n, d->param, d->scratch);
        if (result != d->gold || memcmp(a, d->a, d->size_a) || memcmp(b, d->b, d->size_b)) {
            fprintf(stderr, "mismatch or input write at length %u, param %u, offset %u\n",
                    d->n, d->param, d->offset);
            exit(4);
        }
    }
    free(a);
    free(b);
}

static void check_edges(void)
{
    const unsigned lengths[] = {0,1,2,3,4,5,7,8,9,15,16,17,31,32,33,63,64,65,127,257};
    unsigned checks = 0;
    for (unsigned j = 0; j < COUNT(lengths); ++j) {
        for (unsigned p = 0; p < COUNT(parameters); ++p) {
            for (unsigned mode = 0; mode < 5; ++mode) {
                data d = make(lengths[j]*TILE, (mode & 1)*ALIGNMENT, parameters[p],
                              231 + j*97 + p, mode);
                verify(&d);
                release(&d);
                ++checks;
            }
        }
    }
    for (unsigned i = 0; i < COUNT(train); ++i) {
        data d = make(train[i], 0, argument(i, 0), 172 + 137*i, 0);
        verify(&d);
        release(&d);
        ++checks;
    }
    printf("%u\n", checks);
}

static volatile uint32_t sink;
typedef struct { uint64_t wall, cpu, counter[4]; int unavailable[4]; } total;
static uint64_t batch(function *fn, data *d, unsigned reps, total *out)
{
    reading before[4], after[4];
    snapshot(before);
    uint64_t wall = ns(CLOCK_MONOTONIC), cpu = ns(CLOCK_THREAD_CPUTIME_ID);
    uint32_t diff = 0;
    for (unsigned i = 0; i < reps; ++i)
        diff |= fn(d->a+d->offset, d->b+d->offset, d->n, d->param, d->scratch) ^ d->gold;
    sink = diff;
    cpu = ns(CLOCK_THREAD_CPUTIME_ID) - cpu;
    wall = ns(CLOCK_MONOTONIC) - wall;
    snapshot(after);
    if (diff || !wall || !cpu) exit(5);
    if (out) {
        out->wall += wall;
        out->cpu += cpu;
        for (unsigned i = 0; i < 4; ++i) {
            reading x = before[i], y = after[i];
            // Never scale a time-sliced PMU event into an apparent count.
            if (x.enabled && y.enabled > x.enabled && y.running >= x.running &&
                y.running - x.running == y.enabled - x.enabled && y.count >= x.count)
                out->counter[i] += y.count - x.count;
            else out->unavailable[i] = 1;
        }
    }
    return cpu;
}

int main(int argc, char **argv)
{
    if (argc == 1) { check_edges(); return 0; }
    if (argc != 6) return 6;
    int held = atoi(argv[1]), control = atoi(argv[2]), pin = atoi(argv[5]);
    unsigned rounds = atoi(argv[3]), ms = atoi(argv[4]);
#if defined(__linux__)
    if (pin >= 0) {
        cpu_set_t set;
        if (pin >= CPU_SETSIZE) return 7;
        CPU_ZERO(&set);
        CPU_SET(pin, &set);
        if (sched_setaffinity(0, sizeof(set), &set)) return 7;
    }
#endif
    open_counters();
    for (unsigned i = 0; i < (held ? COUNT(holdout) : COUNT(train)); ++i) {
        unsigned n = held ? holdout[i] : train[i];
        data d = make(n, held ? ALIGNMENT : 0, argument(i, held),
                      (held ? 83121 : 172) + 137*i, 0);
        verify(&d);
        function *second = control ? reference : kernel;
        // Calibrate both paths. Each batch then does the same fixed work.
        unsigned reps = 1;
        while (reps < (1u << 26)) {
            uint64_t a = batch(reference, &d, reps, 0);
            uint64_t b = batch(second, &d, reps, 0);
            uint64_t fast = a < b ? a : b;
            if (fast >= ms*1000000ull) break;
            unsigned scale = (unsigned)(ms*1000000ull / fast);
            reps *= scale < 2 ? 2 : (scale > 16 ? 16 : scale);
        }
        // Interleave short slices to reduce frequency and scheduling drift.
        // Sum the slices first. A quartet still yields just one observation.
        unsigned slices = reps >= 64 ? 32 : 1;
        reps = (reps + slices - 1) / slices;
        for (unsigned r = 0; r < rounds; ++r) {
            total totals[4] = {0};
            for (unsigned j = 0; j < slices; ++j) {
                for (unsigned k = 0; k < 4; ++k) {
                    unsigned slot = (j & 1) ? (k ^ 1) : k;
                    int middle = (slot == 1 || slot == 2) ^ (r & 1);
                    batch(middle ? second : reference, &d, reps, &totals[slot]);
                }
            }
            for (unsigned k = 0; k < 4; ++k) {
                total *t = totals+k;
                printf("%u %llu %llu", reps*slices, (unsigned long long)t->wall,
                       (unsigned long long)t->cpu);
                for (unsigned j = 0; j < 4; ++j) {
                    if (t->unavailable[j]) printf(" -");
                    else printf(" %llu", (unsigned long long)t->counter[j]);
                }
                putchar(10);
            }
        }
        release(&d);
    }
    return 0;
}
