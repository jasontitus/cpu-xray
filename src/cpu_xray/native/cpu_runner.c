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
 *   3. `cpu_runner exec [--cwd DIR] -- <prog> [args...]`
 *        Executes `<prog>` under QOS_CLASS_USER_INTERACTIVE, captures child hardware
 *        `cycles`, `instructions`, `p_cycles`, `p_instructions`, `energy_nj`, and `wall_ns`
 *        using `waitid(WNOWAIT)` + `proc_pid_rusage(RUSAGE_INFO_V6)` before reaping.
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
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
    uint64_t user_ns;
    uint64_t sys_ns;
    uint64_t energy_nj;
    uint64_t phys_footprint;
    uint64_t pageins;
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
        hw_counters_t c0 = read_pid_counters(getpid());
        uint64_t t0 = now_ns();
        uint32_t end_idx = run_serial_chase(arena, 0, steps);
        uint64_t t1 = now_ns();
        hw_counters_t c1 = read_pid_counters(getpid());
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

static int cmd_exec(const char *cwd, char **child_argv, const char *stdout_path) {
    promote_qos();
    uint64_t t0 = now_ns();
    pid_t pid = fork();
    if (pid < 0) {
        fprintf(stderr, "{\"ok\":false,\"error\":\"fork_failed\"}\n");
        return 1;
    }
    if (pid == 0) {
        promote_qos();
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
        int devnull_err = open("/dev/null", O_WRONLY);
        if (devnull_err < 0 || dup2(devnull_err, STDERR_FILENO) < 0) {
            _exit(126);
        }
        if (devnull_err != STDERR_FILENO) close(devnull_err);
        execvp(child_argv[0], child_argv);
        _exit(127);
    }

    siginfo_t inf;
    memset(&inf, 0, sizeof(inf));
    int wrc;
    do {
        wrc = waitid(P_PID, (id_t)pid, &inf, WEXITED | WNOWAIT);
    } while (wrc < 0 && errno == EINTR);
    uint64_t t1 = now_ns();
    hw_counters_t hc = {0};
    if (wrc == 0) hc = read_pid_counters(pid);

    int status = 0;
    pid_t waited;
    do {
        waited = waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
    int exit_code = waited < 0 || wrc < 0 ? 125 :
        WIFEXITED(status) ? WEXITSTATUS(status) :
        WIFSIGNALED(status) ? 128 + WTERMSIG(status) : 125;

    double ipc = (hc.cycles > 0) ? ((double)hc.instructions / (double)hc.cycles) : 0.0;
    char pcore_share[32] = "null";
    if (hc.residency_known) {
        snprintf(pcore_share, sizeof(pcore_share), "%.17g", (double)hc.p_cycles / (double)hc.cycles);
    }
    char energy_nj[32] = "null";
    if (hc.energy_valid) {
        snprintf(energy_nj, sizeof(energy_nj), "%" PRIu64, hc.energy_nj);
    }

    printf(
        "{\"ok\":%s,\"waitid_rc\":%d,\"exit_code\":%d,\"wall_ns\":%" PRIu64
        ",\"user_ns\":%" PRIu64 ",\"sys_ns\":%" PRIu64
        ",\"pmu_ok\":%s,\"cycles\":%" PRIu64 ",\"instructions\":%" PRIu64
        ",\"ipc\":%.4f,\"p_cycles\":%" PRIu64 ",\"p_instructions\":%" PRIu64
        ",\"residency_known\":%s,\"pcore_cycle_share\":%s,\"energy_valid\":%s,\"energy_nj\":%s"
        ",\"peak_phys_footprint_bytes\":%" PRIu64 ",\"pageins\":%" PRIu64 "}\n",
        (exit_code == 0) ? "true" : "false",
        wrc,
        exit_code,
        (uint64_t)(t1 - t0),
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
        hc.pageins
    );
    return (exit_code == 0) ? 0 : 2;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: cpu_runner <host-info | mem-ladder [max_kb] | exec [--cwd DIR] [--stdout FILE] -- cmd ...>\n");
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
        int i = 2;
        while (i < argc) {
            if (strcmp(argv[i], "--") == 0) {
                i++;
                break;
            } else if (strcmp(argv[i], "--cwd") == 0 && i + 1 < argc) {
                cwd = argv[i + 1];
                i += 2;
            } else if (strcmp(argv[i], "--stdout") == 0 && i + 1 < argc) {
                stdout_path = argv[i + 1];
                i += 2;
            } else {
                break;
            }
        }
        if (i >= argc) {
            fprintf(stderr, "{\"ok\":false,\"error\":\"missing_exec_argv\"}\n");
            return 1;
        }
        return cmd_exec(cwd, &argv[i], stdout_path);
    }
    fprintf(stderr, "{\"ok\":false,\"error\":\"unknown_subcommand\"}\n");
    return 1;
}
