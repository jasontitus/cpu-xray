/*
 * cpu_runner.c — Zero-dependency native CPU hardware counter & memory-hierarchy probe.
 *
 * Modes (CLI subcommands):
 *   1. `cpu_runner host-info`
 *        Emits JSON with host CPU/cache sysctls, loadavg, and PMU counter availability.
 *   2. `cpu_runner mem-ladder [max_kb]`
 *        Runs Sattolo single-cycle random pointer-chase latency ladder (4 KiB .. max_kb)
 *        measuring exact nanoseconds/load AND hardware cycles/load (via RUSAGE_INFO_V6),
 *        plus MLP=1 vs MLP=8 parallel pointer-chase speedup and streaming read GB/s.
 *   3. `cpu_runner exec [--cwd DIR] [--stdin FILE] [--stdout FILE] [--pin-cpu LIST] -- <prog> [args...]`
 *        macOS: executes `<prog>` under QOS_CLASS_USER_INTERACTIVE, captures child hardware
 *        `cycles`, `instructions`, `p_cycles`, `p_instructions`, `energy_nj`, and `wall_ns`
 *        using `waitid(WNOWAIT)` + `proc_pid_rusage(RUSAGE_INFO_V6)` before reaping.
 *        Linux: attaches `perf_event_open` counters (hardware cycles/instructions when
 *        the PMU is exposed, per-PMU cycles on hybrid hosts, and the task-clock CPU-time
 *        software counter) to the gated child with enable_on_exec + inherit, then reads
 *        them after exit. `--pin-cpu 2` / `2,3` / `2-3` applies sched_setaffinity (Linux only).
 */

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach/mach_time.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

#if defined(__linux__)
#include <dirent.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void promote_qos(void) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

typedef struct {
    int ok;
    int residency_known;
    int energy_valid;
    uint64_t cycles;
    uint64_t instructions;
    uint64_t p_cycles;
    uint64_t p_instructions;
    uint64_t child_cpu_ns;
    uint64_t user_ns;
    uint64_t sys_ns;
    uint64_t energy_nj;
    uint64_t phys_footprint;
    uint64_t pageins;
    uint64_t task_clock_ns;   /* Linux task-clock software counter (CPU time) */
    int task_clock_valid;
} hw_counters_t;

static hw_counters_t read_pid_counters(pid_t pid) {
    hw_counters_t out;
    memset(&out, 0, sizeof(out));
#if defined(__APPLE__)
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        (void)mach_timebase_info(&tb);
        if (tb.denom == 0) {
            tb.numer = 1;
            tb.denom = 1;
        }
    }
#if defined(RUSAGE_INFO_V6)
    struct rusage_info_v6 ri6;
    memset(&ri6, 0, sizeof(ri6));
    if (proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t *)&ri6) == 0) {
        out.ok = ri6.ri_cycles > 0 && ri6.ri_instructions > 0;
        out.residency_known = out.ok && ri6.ri_pcycles <= ri6.ri_cycles;
        out.cycles = ri6.ri_cycles;
        out.instructions = ri6.ri_instructions;
        out.p_cycles = ri6.ri_pcycles;
        out.p_instructions = ri6.ri_pinstructions;
        out.child_cpu_ns = ((ri6.ri_child_user_time + ri6.ri_child_system_time) * tb.numer) / tb.denom;
        out.user_ns = (ri6.ri_user_time * tb.numer) / tb.denom;
        out.sys_ns = (ri6.ri_system_time * tb.numer) / tb.denom;
        out.energy_nj = ri6.ri_energy_nj;
        /* V6 exists even on kernels without per-process energy accounting. */
        static int energy_supported = -1;
        if (energy_supported < 0) {
            int capability = 0;
            size_t size = sizeof(capability);
            energy_supported = sysctlbyname("kern.pervasive_energy", &capability,
                                            &size, NULL, 0) == 0 && capability == 1;
        }
        out.energy_valid = energy_supported;
        out.phys_footprint = ri6.ri_lifetime_max_phys_footprint;
        out.pageins = ri6.ri_pageins;
        return out;
    }
#endif
    struct rusage_info_v4 ri4;
    memset(&ri4, 0, sizeof(ri4));
    if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&ri4) == 0) {
        out.ok = ri4.ri_cycles > 0 && ri4.ri_instructions > 0;
        out.cycles = ri4.ri_cycles;
        out.instructions = ri4.ri_instructions;
        out.child_cpu_ns = ((ri4.ri_child_user_time + ri4.ri_child_system_time) * tb.numer) / tb.denom;
        out.user_ns = (ri4.ri_user_time * tb.numer) / tb.denom;
        out.sys_ns = (ri4.ri_system_time * tb.numer) / tb.denom;
        out.phys_footprint = ri4.ri_lifetime_max_phys_footprint;
        out.pageins = ri4.ri_pageins;
        return out;
    }
#else
    (void)pid;
#endif
    return out;
}

#if defined(__linux__)
/*
 * Linux perf_event_open backend.
 *
 * Counters are opened on a forked child that is blocked on a pipe, with
 * enable_on_exec + inherit, so they cover exactly the exec'd workload and all
 * of its threads/descendants (the same scope as `perf stat -- cmd`).
 *
 * - Hardware cycles/instructions are optional: many VMs expose no PMU.
 * - task-clock (CPU time) is a software counter and is always attempted.
 * - Hybrid Intel hosts expose separate `cpu_core` / `cpu_atom` PMUs; cycles are
 *   opened per PMU so P-core residency is measured rather than assumed.
 *   Homogeneous hosts have only P-cores by construction, so residency is 1.0.
 */
static long perf_open(struct perf_event_attr *attr, pid_t pid, int cpu) {
    return syscall(SYS_perf_event_open, attr, pid, cpu, -1, 0);
}

static int open_counter(uint32_t type, uint64_t config, pid_t pid, int on_exec) {
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.size = sizeof(attr);
    attr.type = type;
    attr.config = config;
    attr.disabled = 1;
    attr.inherit = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.enable_on_exec = on_exec ? 1 : 0;
    /* Detect multiplexing: a PMU shared with other perf users (or a vPMU with
       few counters) time-slices events, and raw counts then cover different
       intervals. read_counter() rejects such counts instead of scaling them. */
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    int fd = (int)perf_open(&attr, pid, -1);
    if (fd < 0 && type == PERF_TYPE_SOFTWARE) {
        /* Software counters do not need exclude_kernel under paranoid<=2 but some
           kernels reject it for task-clock; retry including kernel time. */
        attr.exclude_kernel = 0;
        fd = (int)perf_open(&attr, pid, -1);
    }
    if (fd >= 0 && !on_exec) {
        (void)ioctl(fd, PERF_EVENT_IOC_RESET, 0);
        (void)ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
    }
    return fd;
}

/* Hybrid cpu_core/cpu_atom events only run while the task is on that core
   type, so running < enabled is expected there; their sum covers the run. */
static uint64_t read_hybrid_counter(int fd, int *ok) {
    uint64_t data[3] = {0, 0, 0};
    if (fd < 0 || read(fd, data, sizeof(data)) != (ssize_t)sizeof(data)) {
        if (ok) *ok = 0;
        return 0;
    }
    return data[0];
}

static uint64_t read_counter(int fd, int *ok) {
    uint64_t data[3] = {0, 0, 0}; /* value, time_enabled, time_running */
    if (fd < 0 || read(fd, data, sizeof(data)) != (ssize_t)sizeof(data)) {
        if (ok) *ok = 0;
        return 0;
    }
    if (data[2] < data[1]) {
        /* Multiplexed: the counter ran for only part of the workload. */
        if (ok) *ok = 0;
        return 0;
    }
    return data[0];
}

static int read_pmu_type(const char *name) {
    char path[256];
    snprintf(path, sizeof(path), "/sys/bus/event_source/devices/%s/type", name);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int type = -1;
    if (fscanf(f, "%d", &type) != 1) type = -1;
    fclose(f);
    return type;
}

/* 1 = homogeneous (no hybrid PMUs and equal cpu_capacity), 0 = hybrid, -1 = unknown. */
static int host_is_homogeneous(void) {
    if (read_pmu_type("cpu_core") >= 0 || read_pmu_type("cpu_atom") >= 0) return 0;
    long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    long first = -1;
    for (long i = 0; i < ncpu && i < 4096; i++) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/cpu_capacity", i);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        long cap = -1;
        int ok = fscanf(f, "%ld", &cap) == 1;
        fclose(f);
        if (!ok) return -1;
        if (first < 0) first = cap;
        else if (cap != first) return 0;
    }
    return 1;
}

typedef struct {
    int cycles_fd, instructions_fd, task_clock_fd, core_cycles_fd, atom_cycles_fd, atom_instructions_fd;
    int hybrid;
} linux_counters_t;

static void linux_counters_open(linux_counters_t *c, pid_t pid, int on_exec) {
    memset(c, 0, sizeof(*c));
    c->cycles_fd = c->instructions_fd = c->task_clock_fd = c->core_cycles_fd = c->atom_cycles_fd = -1;
    c->atom_instructions_fd = -1;
    int core_type = read_pmu_type("cpu_core");
    int atom_type = read_pmu_type("cpu_atom");
    c->hybrid = core_type >= 0 && atom_type >= 0;
    if (c->hybrid) {
        /* Extended hardware type: PMU type in the high 32 bits (Linux >= 6.0). */
        uint64_t cycles = PERF_COUNT_HW_CPU_CYCLES;
        uint64_t instructions = PERF_COUNT_HW_INSTRUCTIONS;
        c->core_cycles_fd = open_counter(PERF_TYPE_HARDWARE, ((uint64_t)core_type << 32) | cycles, pid, on_exec);
        c->atom_cycles_fd = open_counter(PERF_TYPE_HARDWARE, ((uint64_t)atom_type << 32) | cycles, pid, on_exec);
        /* Instructions on both PMUs are summed by opening each separately. */
        c->instructions_fd = open_counter(PERF_TYPE_HARDWARE, ((uint64_t)core_type << 32) | instructions, pid, on_exec);
        c->atom_instructions_fd = open_counter(PERF_TYPE_HARDWARE, ((uint64_t)atom_type << 32) | instructions, pid, on_exec);
        c->cycles_fd = -1;
    } else {
        c->cycles_fd = open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, pid, on_exec);
        c->instructions_fd = open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, pid, on_exec);
    }
    c->task_clock_fd = open_counter(PERF_TYPE_SOFTWARE, PERF_COUNT_SW_TASK_CLOCK, pid, on_exec);
}

/* Fills counters; returns 1 when hardware cycles+instructions are valid. */
static hw_counters_t linux_counters_read(linux_counters_t *c) {
    hw_counters_t out;
    memset(&out, 0, sizeof(out));
    int ok = 1;
    if (c->hybrid) {
        int core_ok = 1, atom_ok = 1;
        uint64_t core = read_hybrid_counter(c->core_cycles_fd, &core_ok);
        uint64_t atom = read_hybrid_counter(c->atom_cycles_fd, &atom_ok);
        out.instructions = read_hybrid_counter(c->instructions_fd, &ok);
        out.instructions += read_hybrid_counter(c->atom_instructions_fd, &ok);
        out.cycles = (core_ok ? core : 0) + (atom_ok ? atom : 0);
        out.p_cycles = core_ok ? core : 0;
        ok = ok && core_ok && atom_ok;
        out.residency_known = ok && out.cycles > 0;
    } else {
        out.cycles = read_counter(c->cycles_fd, &ok);
        out.instructions = read_counter(c->instructions_fd, &ok);
        out.p_cycles = out.cycles;
        out.residency_known = ok && out.cycles > 0 && host_is_homogeneous() == 1;
    }
    out.ok = ok && out.cycles > 0 && out.instructions > 0;
    if (!out.ok) {
        out.residency_known = 0;
        out.cycles = out.instructions = out.p_cycles = 0;
    }
    int task_ok = 1;
    out.task_clock_ns = read_counter(c->task_clock_fd, &task_ok);
    out.task_clock_valid = task_ok && c->task_clock_fd >= 0 && out.task_clock_ns > 0;
    return out;
}

static void linux_counters_close(linux_counters_t *c) {
    int fds[] = {c->cycles_fd, c->instructions_fd, c->task_clock_fd, c->core_cycles_fd, c->atom_cycles_fd,
                 c->atom_instructions_fd};
    for (size_t i = 0; i < sizeof(fds) / sizeof(fds[0]); i++) {
        if (fds[i] >= 0) close(fds[i]);
    }
}

static const char *linux_counter_source(const hw_counters_t *hc) {
    if (hc->ok) return "perf_event_hardware";
    if (hc->task_clock_valid) return "perf_event_task_clock";
    return "none";
}

/* Self-measurement for the memory ladder: lazily opened, enabled counters. */
static linux_counters_t self_counters;
static int self_counters_ready = 0;

static hw_counters_t linux_self_counters(void) {
    if (!self_counters_ready) {
        linux_counters_open(&self_counters, 0, 0);
        self_counters_ready = 1;
    }
    return linux_counters_read(&self_counters);
}

static void json_escape_into(char *dst, size_t cap, const char *src) {
    size_t j = 0;
    for (size_t i = 0; src[i] && j + 2 < cap; i++) {
        unsigned char ch = (unsigned char)src[i];
        if (ch == '"' || ch == '\\') {
            dst[j++] = '\\';
            dst[j++] = (char)ch;
        } else if (ch >= 0x20) {
            dst[j++] = (char)ch;
        }
    }
    dst[j] = '\0';
}

static void read_cpuinfo_brand(char *brand, size_t cap) {
    snprintf(brand, cap, "unknown");
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "model name", 10) == 0 || strncmp(line, "Hardware", 8) == 0) {
            char *colon = strchr(line, ':');
            if (colon) {
                colon++;
                while (*colon == ' ' || *colon == '\t') colon++;
                colon[strcspn(colon, "\n")] = '\0';
                json_escape_into(brand, cap, colon);
            }
            break;
        }
    }
    fclose(f);
}

static int parse_cpu_list(const char *text, cpu_set_t *set);

/* Physical cores, counting each SMT sibling group once; only P-cores on hybrid
   Intel hosts. Falls back to logical CPUs when sysfs topology is unreadable. */
static long physical_core_count(long logical) {
    long ncpu = sysconf(_SC_NPROCESSORS_CONF), cores = 0;
    cpu_set_t performance;
    int hybrid = 0;
    FILE *pmu = fopen("/sys/devices/cpu_core/cpus", "r");
    if (pmu) {
        char list[1024];
        if (fgets(list, sizeof(list), pmu)) {
            list[strcspn(list, "\n")] = '\0';
            hybrid = parse_cpu_list(list, &performance) == 0;
        }
        fclose(pmu);
    }
    for (long i = 0; i < ncpu; i++) {
        if (hybrid && (i >= CPU_SETSIZE || !CPU_ISSET((int)i, &performance))) continue;
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list", i);
        FILE *f = fopen(path, "r");
        if (!f) continue; /* offline CPUs have no topology */
        long first = -1;
        if (fscanf(f, "%ld", &first) == 1 && first == i) cores++;
        fclose(f);
    }
    return cores > 0 ? cores : (logical > 0 ? logical : 1);
}

/* Per-CPU cache size in bytes from sysfs (level 1 Data/Instruction, 2, 3). */
static int64_t sysfs_cache_bytes(int level, const char *kind) {
    for (int index = 0; index < 16; index++) {
        char path[256], buf[64];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/level", index);
        FILE *f = fopen(path, "r");
        if (!f) break;
        int lvl = 0;
        int ok = fscanf(f, "%d", &lvl) == 1;
        fclose(f);
        if (!ok || lvl != level) continue;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/type", index);
        f = fopen(path, "r");
        if (!f) continue;
        ok = fgets(buf, sizeof(buf), f) != NULL;
        fclose(f);
        if (!ok) continue;
        buf[strcspn(buf, "\n")] = '\0';
        if (kind && strcmp(buf, kind) != 0 && strcmp(buf, "Unified") != 0) continue;
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%d/size", index);
        f = fopen(path, "r");
        if (!f) continue;
        long long size = 0;
        char unit = 0;
        int n = fscanf(f, "%lld%c", &size, &unit);
        fclose(f);
        if (n < 1) continue;
        if (unit == 'K') size *= 1024LL;
        else if (unit == 'M') size *= 1024LL * 1024LL;
        return (int64_t)size;
    }
    return -1;
}

static int64_t sysfs_line_size(void) {
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size", "r");
    if (!f) return -1;
    long long v = -1;
    if (fscanf(f, "%lld", &v) != 1) v = -1;
    fclose(f);
    return (int64_t)v;
}
#endif

#if defined(__APPLE__)
static int64_t sysctl_i64(const char *name) {
    int64_t val = 0;
    size_t sz = sizeof(val);
    if (sysctlbyname(name, &val, &sz, NULL, 0) == 0) {
        return val;
    }
    int32_t v32 = 0;
    sz = sizeof(v32);
    if (sysctlbyname(name, &v32, &sz, NULL, 0) == 0) {
        return (int64_t)v32;
    }
    return -1;
}
#endif

static int cmd_host_info(void) {
    promote_qos();
    hw_counters_t self_c = read_pid_counters(getpid());
    double loadavg[3] = {-1.0, -1.0, -1.0};
    (void)getloadavg(loadavg, 3);

#if defined(__APPLE__)
    char brand[128] = "unknown";
    size_t bsz = sizeof(brand) - 1;
    (void)sysctlbyname("machdep.cpu.brand_string", brand, &bsz, NULL, 0);
    int64_t mem_bytes = sysctl_i64("hw.memsize");
    int64_t p_cores = sysctl_i64("hw.perflevel0.physicalcpu");
    int64_t e_cores = sysctl_i64("hw.perflevel1.physicalcpu");
    int64_t p_l1i = sysctl_i64("hw.perflevel0.l1icachesize");
    int64_t p_l1d = sysctl_i64("hw.perflevel0.l1dcachesize");
    int64_t p_l2 = sysctl_i64("hw.perflevel0.l2cachesize");
    int64_t e_l1d = sysctl_i64("hw.perflevel1.l1dcachesize");
    int64_t e_l2 = sysctl_i64("hw.perflevel1.l2cachesize");
    int64_t line_sz = sysctl_i64("hw.cachelinesize");

    printf(
        "{\"ok\":true,\"os\":\"darwin\",\"brand\":\"%s\",\"mem_bytes\":%" PRId64
        ",\"p_cores\":%" PRId64 ",\"e_cores\":%" PRId64
        ",\"p_l1i_bytes\":%" PRId64 ",\"p_l1d_bytes\":%" PRId64 ",\"p_l2_bytes\":%" PRId64
        ",\"e_l1d_bytes\":%" PRId64 ",\"e_l2_bytes\":%" PRId64 ",\"cacheline_bytes\":%" PRId64
        ",\"loadavg_1m\":%.3f,\"pmu_counters_available\":%s}\n",
        brand,
        mem_bytes,
        p_cores,
        e_cores,
        p_l1i,
        p_l1d,
        p_l2,
        e_l1d,
        e_l2,
        line_sz,
        loadavg[0],
        self_c.ok ? "true" : "false"
    );
#elif defined(__linux__)
    (void)self_c;
    long ncores = sysconf(_SC_NPROCESSORS_ONLN);
    char brand[256];
    read_cpuinfo_brand(brand, sizeof(brand));
    hw_counters_t probe = linux_self_counters();
    int homogeneous = host_is_homogeneous();
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    int64_t mem_bytes = (pages > 0 && page_size > 0) ? (int64_t)pages * (int64_t)page_size : -1;
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    int affinity_cpus = sched_getaffinity(0, sizeof(allowed), &allowed) == 0 ? CPU_COUNT(&allowed) : -1;
    printf(
        "{\"ok\":true,\"os\":\"linux\",\"brand\":\"%s\",\"mem_bytes\":%" PRId64
        ",\"p_cores\":%ld,\"e_cores\":%s,\"hybrid\":%s,\"affinity_cpus\":%d"
        ",\"p_l1i_bytes\":%" PRId64 ",\"p_l1d_bytes\":%" PRId64 ",\"p_l2_bytes\":%" PRId64
        ",\"l3_bytes\":%" PRId64 ",\"cacheline_bytes\":%" PRId64
        ",\"loadavg_1m\":%.3f,\"pmu_counters_available\":%s"
        ",\"task_clock_available\":%s,\"counter_source\":\"%s\"}\n",
        brand,
        mem_bytes,
        physical_core_count(ncores),
        homogeneous == 1 ? "0" : "null",
        homogeneous == 0 ? "true" : (homogeneous == 1 ? "false" : "null"),
        affinity_cpus,
        sysfs_cache_bytes(1, "Instruction"),
        sysfs_cache_bytes(1, "Data"),
        sysfs_cache_bytes(2, NULL),
        sysfs_cache_bytes(3, NULL),
        sysfs_line_size(),
        loadavg[0],
        probe.ok ? "true" : "false",
        probe.task_clock_valid ? "true" : "false",
        linux_counter_source(&probe)
    );
#else
    long ncores = sysconf(_SC_NPROCESSORS_ONLN);
    printf(
        "{\"ok\":true,\"os\":\"linux_or_posix\",\"p_cores\":%ld,\"e_cores\":0"
        ",\"loadavg_1m\":%.3f,\"pmu_counters_available\":%s}\n",
        ncores > 0 ? ncores : 1,
        loadavg[0],
        self_c.ok ? "true" : "false"
    );
#endif
    return 0;
}

/* SplitMix64 PRNG for Sattolo cyclic permutation (single Hamiltonian cycle, stride-64B cache lines) */
static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Each arena slot is 64 bytes (1 cache line) to prevent spatial within-line hits */
typedef struct {
    uint32_t next;
    uint32_t pad[15];
} __attribute__((aligned(64))) line_node_t;

static void build_sattolo_cycle(line_node_t *nodes, uint32_t n, uint64_t seed) {
    uint32_t *perm = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!perm) {
        abort();
    }
    for (uint32_t i = 0; i < n; i++) {
        perm[i] = i;
    }
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = (uint32_t)(splitmix64(&seed) % (uint64_t)i); /* strictly < i => single cycle! */
        uint32_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    for (uint32_t i = 0; i < n; i++) {
        nodes[i].next = perm[i];
        nodes[i].pad[0] = i;
    }
    free(perm);
}

__attribute__((noinline))
static uint32_t run_serial_chase(const line_node_t *nodes, uint32_t start, uint64_t steps) {
    uint32_t idx = start;
    for (uint64_t i = 0; i < steps; i += 8) {
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
        idx = nodes[idx].next;
    }
    return idx;
}

__attribute__((noinline))
static uint32_t run_mlp8_chase(const line_node_t *nodes, uint32_t mask, uint64_t steps_per_lane) {
    uint32_t i0 = 0 & mask;
    uint32_t i1 = (mask / 8 + 1) & mask;
    uint32_t i2 = (2 * (mask / 8) + 3) & mask;
    uint32_t i3 = (3 * (mask / 8) + 5) & mask;
    uint32_t i4 = (4 * (mask / 8) + 7) & mask;
    uint32_t i5 = (5 * (mask / 8) + 11) & mask;
    uint32_t i6 = (6 * (mask / 8) + 13) & mask;
    uint32_t i7 = (7 * (mask / 8) + 17) & mask;
    for (uint64_t s = 0; s < steps_per_lane; s++) {
        i0 = nodes[i0].next;
        i1 = nodes[i1].next;
        i2 = nodes[i2].next;
        i3 = nodes[i3].next;
        i4 = nodes[i4].next;
        i5 = nodes[i5].next;
        i6 = nodes[i6].next;
        i7 = nodes[i7].next;
    }
    return i0 ^ i1 ^ i2 ^ i3 ^ i4 ^ i5 ^ i6 ^ i7;
}

__attribute__((noinline))
static uint64_t run_stream_sum(const uint64_t *buf, size_t n_u64, int reps) {
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int r = 0; r < reps; r++) {
        for (size_t i = 0; i + 8 <= n_u64; i += 8) {
            s0 += buf[i] ^ buf[i + 4];
            s1 += buf[i + 1] ^ buf[i + 5];
            s2 += buf[i + 2] ^ buf[i + 6];
            s3 += buf[i + 3] ^ buf[i + 7];
        }
    }
    return s0 ^ s1 ^ s2 ^ s3;
}

static int cmd_mem_ladder(int max_kb) {
    promote_qos();
    const int tiers_kb[] = {16, 32, 64, 128, 256, 512, 1024, 4096, 8192, 16384, 32768, 65536, 98304};
    const int n_tiers = (int)(sizeof(tiers_kb) / sizeof(tiers_kb[0]));
    if (max_kb < 256) {
        max_kb = 256;
    }
    size_t max_bytes = (size_t)max_kb * 1024ULL;
    line_node_t *arena = NULL;
    if (posix_memalign((void **)&arena, 4096, max_bytes) != 0 || !arena) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"alloc_failed\"}\n");
        return 1;
    }
    memset(arena, 1, max_bytes);

    /* Warm up P-core frequency before measuring */
    volatile uint64_t sink = 0;
    for (uint64_t w = 0; w < 25000000ULL; w++) {
        sink += (w ^ (sink >> 1));
    }

    printf("{\"ok\":true,\"ladder\":[");
    int printed = 0;
    for (int t = 0; t < n_tiers; t++) {
        int kb = tiers_kb[t];
        if (kb > max_kb) {
            break;
        }
        uint32_t n_nodes = (uint32_t)(((size_t)kb * 1024ULL) / sizeof(line_node_t));
        if (n_nodes < 16) {
            continue;
        }
        build_sattolo_cycle(arena, n_nodes, 0x123456789ABCDEF0ULL + (uint64_t)kb);
        /* Touch once for warm cache residency */
        sink ^= run_serial_chase(arena, 0, n_nodes < 65536 ? 65536ULL : (uint64_t)n_nodes * 2ULL);

        uint64_t steps = (kb <= 256) ? 4000000ULL : ((kb <= 8192) ? 1500000ULL : 400000ULL);
#if defined(__linux__)
        hw_counters_t c0 = linux_self_counters();
#else
        hw_counters_t c0 = read_pid_counters(getpid());
#endif
        uint64_t t0 = now_ns();
        uint32_t end_idx = run_serial_chase(arena, 0, steps);
        uint64_t t1 = now_ns();
#if defined(__linux__)
        hw_counters_t c1 = linux_self_counters();
#else
        hw_counters_t c1 = read_pid_counters(getpid());
#endif
        sink ^= end_idx;

        double ns_per_load = (double)(t1 - t0) / (double)steps;
        int pmu_ok = c0.ok && c1.ok && c1.cycles > c0.cycles;
        char cycles_per_load[32] = "null";
        if (pmu_ok) {
            snprintf(cycles_per_load, sizeof(cycles_per_load), "%.2f",
                     (double)(c1.cycles - c0.cycles) / (double)steps);
        }
        if (printed > 0) {
            printf(",");
        }
        printf("{\"size_kb\":%d,\"ns_per_load\":%.3f,\"pmu_ok\":%s,\"cycles_per_load\":%s}",
               kb, ns_per_load, pmu_ok ? "true" : "false", cycles_per_load);
        printed++;
    }
    printf("],");

    /* MLP=1 vs MLP=8 parallel pointer-chase speedup at min(max_kb, 32768) KiB */
    int mlp_kb = (max_kb >= 32768) ? 32768 : max_kb;
    /* Power-of-two node count for mask */
    uint32_t raw_nodes = (uint32_t)(((size_t)mlp_kb * 1024ULL) / sizeof(line_node_t));
    uint32_t pow2_nodes = 16;
    while (pow2_nodes * 2 <= raw_nodes) {
        pow2_nodes *= 2;
    }
    build_sattolo_cycle(arena, pow2_nodes, 0xCAFEBABE12345678ULL);
    uint64_t total_loads = 400000ULL;
    uint64_t s0 = now_ns();
    sink ^= run_serial_chase(arena, 0, total_loads);
    uint64_t s1 = now_ns();
    uint64_t m0 = now_ns();
    sink ^= run_mlp8_chase(arena, pow2_nodes - 1, total_loads / 8ULL);
    uint64_t m1 = now_ns();
    double serial_ns = (double)(s1 - s0) / (double)total_loads;
    double mlp8_eff_ns = (double)(m1 - m0) / (double)total_loads;
    double mlp8_gain = (mlp8_eff_ns > 0.01) ? (serial_ns / mlp8_eff_ns) : 1.0;

    /* Streaming bandwidth probe on max_bytes buffer */
    size_t stream_bytes = max_bytes >= (16ULL * 1024ULL * 1024ULL) ? (16ULL * 1024ULL * 1024ULL) : max_bytes;
    int reps = (stream_bytes >= 16ULL * 1024ULL * 1024ULL) ? 16 : 64;
    uint64_t b0 = now_ns();
    sink ^= run_stream_sum((const uint64_t *)arena, stream_bytes / sizeof(uint64_t), reps);
    uint64_t b1 = now_ns();
    double total_gbytes = ((double)stream_bytes * (double)reps) / 1e9;
    double stream_gbs = (b1 > b0) ? (total_gbytes / ((double)(b1 - b0) / 1e9)) : 0.0;

    printf(
        "\"mlp_probe\":{\"size_kb\":%u,\"serial_ns_per_load\":%.3f,\"mlp8_effective_ns_per_load\":%.3f,\"mlp8_speedup\":%.2f},"
        "\"stream_read_gbs\":%.2f,\"sink\":%" PRIu64 "}\n",
        (unsigned)((pow2_nodes * sizeof(line_node_t)) / 1024ULL),
        serial_ns,
        mlp8_eff_ns,
        mlp8_gain,
        stream_gbs,
        (uint64_t)sink
    );

    free(arena);
    return 0;
}

#if defined(__linux__)
/* Parse "N", "N,M" and "N-M" lists (as normalized by the Python driver). */
static int parse_cpu_list(const char *text, cpu_set_t *set) {
    CPU_ZERO(set);
    const char *p = text;
    int count = 0;
    while (*p) {
        char *end = NULL;
        long lo = strtol(p, &end, 10);
        if (end == p || lo < 0 || lo >= CPU_SETSIZE) return -1;
        long hi = lo;
        p = end;
        if (*p == '-') {
            const char *start = p + 1;
            hi = strtol(start, &end, 10);
            if (end == start || hi < lo || hi >= CPU_SETSIZE) return -1;
            p = end;
        }
        for (long cpu = lo; cpu <= hi; cpu++) { CPU_SET((int)cpu, set); count++; }
        if (*p == ',') p++;
        else if (*p != '\0') return -1;
    }
    return count > 0 ? 0 : -1;
}
#endif

static int cmd_exec(const char *cwd, char **child_argv, const char *stdout_path, const char *pin_cpus,
                    const char *stdin_path) {
    promote_qos();
    /* Open the input before forking so a missing, non-regular or symlinked file
       fails before any measurement, and every run reads it from offset 0. */
    int in_fd = -1;
    if (stdin_path) { /* an empty path fails open() and is reported, not ignored */
        in_fd = open(stdin_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        struct stat in_st;
        if (in_fd < 0 || fstat(in_fd, &in_st) != 0 || !S_ISREG(in_st.st_mode)) {
            fprintf(stderr, "{\"ok\":false,\"error\":\"invalid_stdin\"}\n");
            if (in_fd >= 0) close(in_fd);
            return 1;
        }
        int flags = fcntl(in_fd, F_GETFL);
        if (flags < 0 || fcntl(in_fd, F_SETFL, flags & ~O_NONBLOCK) != 0) {
            fprintf(stderr, "{\"ok\":false,\"error\":\"invalid_stdin\"}\n");
            close(in_fd);
            return 1;
        }
    }
#if defined(__linux__)
    /* The child waits on this pipe until counters are attached to it, so
       enable_on_exec starts counting exactly at execvp of the workload. */
    int gate[2] = {-1, -1};
    if (pipe2(gate, O_CLOEXEC) != 0) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"pipe_failed\"}\n");
        return 1;
    }
    if (pin_cpus) {
        cpu_set_t set;
        if (parse_cpu_list(pin_cpus, &set) != 0) {
            fprintf(stderr, "{\"ok\":false,\"error\":\"invalid_pin_cpu\"}\n");
            return 1;
        }
        if (sched_setaffinity(0, sizeof(set), &set) != 0) {
            fprintf(stderr, "{\"ok\":false,\"error\":\"pin_cpu_failed\"}\n");
            return 1;
        }
    }
#else
    if (pin_cpus) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"pin_cpu_unsupported\"}\n");
        return 1;
    }
#endif
    uint64_t t0 = now_ns();
    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"fork_failed\"}\n");
        return 1;
    }
    if (pid == 0) {
        promote_qos();
#if defined(__linux__)
        close(gate[1]);
        char go = 0;
        ssize_t got;
        do {
            got = read(gate[0], &go, 1);
        } while (got < 0 && errno == EINTR);
        if (got != 1) {
            _exit(126);
        }
        close(gate[0]);
#endif
        if (cwd && cwd[0] != '\0') {
            if (chdir(cwd) != 0) {
                _exit(126);
            }
        }
        int out_fd = -1;
        if (stdout_path && stdout_path[0] != '\0') {
            out_fd = open(stdout_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
        } else {
            out_fd = open("/dev/null", O_WRONLY);
        }
        if (out_fd < 0 || dup2(out_fd, STDOUT_FILENO) < 0) {
            _exit(126);
        }
        if (out_fd != STDOUT_FILENO) close(out_fd);
        else if (fcntl(out_fd, F_SETFD, 0) != 0) _exit(126); /* dup2(fd, fd) keeps FD_CLOEXEC */
        if (in_fd >= 0) {
            if (dup2(in_fd, STDIN_FILENO) < 0) {
                _exit(126);
            }
            if (in_fd != STDIN_FILENO) close(in_fd);
            else if (fcntl(in_fd, F_SETFD, 0) != 0) _exit(126);
        }
        int devnull_err = open("/dev/null", O_WRONLY);
        if (devnull_err < 0 || dup2(devnull_err, STDERR_FILENO) < 0) {
            _exit(126);
        }
        if (devnull_err != STDERR_FILENO) close(devnull_err);
        execvp(child_argv[0], child_argv);
        _exit(127);
    }

#if defined(__linux__)
    close(gate[0]);
    linux_counters_t counters;
    linux_counters_open(&counters, pid, 1);
    char go = 1;
    ssize_t wrote;
    do {
        wrote = write(gate[1], &go, 1);
    } while (wrote < 0 && errno == EINTR);
    close(gate[1]);
#endif

    siginfo_t inf;
    memset(&inf, 0, sizeof(inf));
    int wrc;
    do {
        wrc = waitid(P_PID, (id_t)pid, &inf, WEXITED | WNOWAIT);
    } while (wrc < 0 && errno == EINTR);
    uint64_t t1 = now_ns();
    hw_counters_t hc;
    memset(&hc, 0, sizeof(hc));
#if defined(__linux__)
    /* Inherited child counts are folded into these fds once descendants exit;
       reading after the workload has exited (but before reaping) is final. */
    if (wrc == 0) hc = linux_counters_read(&counters);
    linux_counters_close(&counters);
#else
    if (wrc == 0) hc = read_pid_counters(pid);
#endif
    if (in_fd >= 0) close(in_fd);

    int status = 0;
    pid_t waited;
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    do {
        waited = wait4(pid, &status, 0, &ru);
    } while (waited < 0 && errno == EINTR);
    int exit_code = waited < 0 || wrc < 0 ? 125 :
        WIFEXITED(status) ? WEXITSTATUS(status) :
        WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 125;
#if defined(__linux__)
    if (waited >= 0) {
        hc.user_ns = (uint64_t)ru.ru_utime.tv_sec * 1000000000ULL + (uint64_t)ru.ru_utime.tv_usec * 1000ULL;
        hc.sys_ns = (uint64_t)ru.ru_stime.tv_sec * 1000000000ULL + (uint64_t)ru.ru_stime.tv_usec * 1000ULL;
        hc.phys_footprint = (uint64_t)ru.ru_maxrss * 1024ULL;  /* KiB on Linux */
        hc.pageins = (uint64_t)ru.ru_majflt;
    }
    const char *counter_source = linux_counter_source(&hc);
#else
    const char *counter_source = hc.ok ? "proc_pid_rusage" : "none";
#endif

    double ipc = (hc.cycles > 0) ? ((double)hc.instructions / (double)hc.cycles) : 0.0;
    char pcore_share[32] = "null";
    if (hc.residency_known) {
        snprintf(pcore_share, sizeof(pcore_share), "%.17g", (double)hc.p_cycles / (double)hc.cycles);
    }
    char energy_nj[32] = "null";
    if (hc.energy_valid) {
        snprintf(energy_nj, sizeof(energy_nj), "%" PRIu64, hc.energy_nj);
    }
    char task_clock[32] = "null";
    if (hc.task_clock_valid) {
        snprintf(task_clock, sizeof(task_clock), "%" PRIu64, hc.task_clock_ns);
    }

    printf(
        "{\"ok\":%s,\"waitid_rc\":%d,\"exit_code\":%d,\"wall_ns\":%" PRIu64
        ",\"child_cpu_ns\":%" PRIu64 ",\"user_ns\":%" PRIu64 ",\"sys_ns\":%" PRIu64
        ",\"pmu_ok\":%s,\"cycles\":%" PRIu64 ",\"instructions\":%" PRIu64
        ",\"ipc\":%.4f,\"p_cycles\":%" PRIu64 ",\"p_instructions\":%" PRIu64
        ",\"residency_known\":%s,\"pcore_cycle_share\":%s,\"energy_valid\":%s,\"energy_nj\":%s"
        ",\"peak_phys_footprint_bytes\":%" PRIu64 ",\"pageins\":%" PRIu64
        ",\"task_clock_ns\":%s,\"counter_source\":\"%s\",\"pinned_cpus\":\"%s\""
        ",\"rusage_valid\":%s,\"minflt\":%ld,\"majflt\":%ld,\"nvcsw\":%ld,\"nivcsw\":%ld"
        ",\"stdin_redirected\":%s}\n",
        (exit_code == 0) ? "true" : "false",
        wrc,
        exit_code,
        (uint64_t)(t1 - t0),
        hc.child_cpu_ns,
        hc.user_ns,
        hc.sys_ns,
        hc.ok ? "true" : "false",
        hc.cycles,
        hc.instructions,
        ipc,
        hc.p_cycles,
        hc.p_instructions,
        hc.residency_known ? "true" : "false",
        pcore_share,
        hc.energy_valid ? "true" : "false",
        energy_nj,
        hc.phys_footprint,
        hc.pageins,
        task_clock,
        counter_source,
        pin_cpus ? pin_cpus : "",
        waited >= 0 ? "true" : "false",
        (long)ru.ru_minflt,
        (long)ru.ru_majflt,
        (long)ru.ru_nvcsw,
        (long)ru.ru_nivcsw,
        in_fd >= 0 ? "true" : "false"
    );
    return (exit_code == 0) ? 0 : 2;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: cpu_runner <host-info | mem-ladder [max_kb] | exec [--cwd DIR] [--stdin FILE] [--stdout FILE] [--pin-cpu LIST] -- cmd ...>\n");
        return 1;
    }
    if (strcmp(argv[1], "host-info") == 0) {
        return cmd_host_info();
    }
    if (strcmp(argv[1], "mem-ladder") == 0) {
        int max_kb = (argc >= 3) ? atoi(argv[2]) : 65536;
        return cmd_mem_ladder(max_kb);
    }
    if (strcmp(argv[1], "exec") == 0) {
        const char *cwd = NULL;
        const char *stdout_path = NULL;
        const char *pin_cpus = NULL;
        const char *stdin_path = NULL;
        int i = 2;
        while (i < argc) {
            if (strcmp(argv[i], "--") == 0) {
                i++;
                break;
            } else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
                cwd = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--stdin") == 0 && i + 1 < argc) {
                stdin_path = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--stdout") == 0 && i + 1 < argc) {
                stdout_path = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--pin-cpu") == 0 && i + 1 < argc) {
                const char *q = argv[i + 1];
                if (!*q) {
                    fprintf(stderr, "{\"ok\":false,\"error\":\"invalid_pin_cpu\"}\n");
                    return 1;
                }
                for (; *q; q++) {
                    if (!((*q >= '0' && *q <= '9') || *q == ',' || *q == '-')) {
                        fprintf(stderr, "{\"ok\":false,\"error\":\"invalid_pin_cpu\"}\n");
                        return 1;
                    }
                }
                pin_cpus = argv[i + 1];
                i += 2;
            } else {
                break;
            }
        }
        if (i >= argc) {
            fprintf(stderr, "{\"ok\":false,\"error\":\"missing_exec_argv\"}\n");
            return 1;
        }
        return cmd_exec(cwd, &argv[i], stdout_path, pin_cpus, stdin_path);
    }
    fprintf(stderr, "{\"ok\":false,\"error\":\"unknown_subcommand\"}\n");
    return 1;
}
