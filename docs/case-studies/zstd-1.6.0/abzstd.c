/* In-process interleaved A/B benchmark for two builds of libzstd.
 *
 * Both libraries are linked into this binary with their exported symbols
 * renamed (base_ZSTD_* / cand_ZSTD_*). For each input file the driver
 * alternates base and candidate operations (ABBA order) every few
 * milliseconds and keeps the fastest per-operation thread CPU time of each
 * side. Host contention drifts on a scale of seconds, so adjacent A/B
 * operations see the same host state; min-of-many then removes interrupts.
 *
 * Every compressed frame is checked bit-identical between the builds, and
 * every decompression is checked against the original input.
 *
 * usage: abzstd LEVEL REPS file...
 */
#define ZSTD_STATIC_LINKING_ONLY
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

typedef struct ZSTD_CCtx_s ZSTD_CCtx;
typedef struct ZSTD_DCtx_s ZSTD_DCtx;
#define DECL(p) \
  ZSTD_CCtx* p##ZSTD_createCCtx(void); ZSTD_DCtx* p##ZSTD_createDCtx(void); \
  size_t p##ZSTD_compressCCtx(ZSTD_CCtx*, void*, size_t, const void*, size_t, int); \
  size_t p##ZSTD_decompressDCtx(ZSTD_DCtx*, void*, size_t, const void*, size_t); \
  size_t p##ZSTD_compressBound(size_t); unsigned p##ZSTD_isError(size_t);
DECL(base_)
DECL(cand_)

static double now(void) {
    struct timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static unsigned char* load(const char* path, size_t* n) {
    FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); *n = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char* b = malloc(*n); if (fread(b, 1, *n, f) != *n) { perror("read"); exit(1); }
    fclose(f); return b;
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s LEVEL REPS files...\n", argv[0]); return 2; }
    int level = atoi(argv[1]), reps = atoi(argv[2]);
    ZSTD_CCtx *cb = base_ZSTD_createCCtx(), *cc = cand_ZSTD_createCCtx();
    ZSTD_DCtx *db = base_ZSTD_createDCtx(), *dc = cand_ZSTD_createDCtx();
    double logc = 0, logd = 0; int nfiles = 0;
    printf("%-10s %10s %9s %9s %8s | %9s %9s %8s\n", "file", "bytes", "c base", "c cand", "c gain", "d base", "d cand", "d gain");
    for (int fi = 3; fi < argc; fi++) {
        size_t n; unsigned char* src = load(argv[fi], &n);
        size_t cap = base_ZSTD_compressBound(n);
        unsigned char *zb = malloc(cap), *zc = malloc(cap), *out = malloc(n);
        double best[4] = {1e9, 1e9, 1e9, 1e9};  /* comp base, comp cand, dec base, dec cand */
        size_t sb = 0, sc = 0;
        for (int r = 0; r < reps; r++) {
            for (int k = 0; k < 4; k++) {
                int cand = ((r & 1) ? (k == 0 || k == 3) : (k == 1 || k == 2));  /* ABBA / BAAB */
                double t0 = now();
                size_t z = cand ? cand_ZSTD_compressCCtx(cc, zc, cap, src, n, level)
                                : base_ZSTD_compressCCtx(cb, zb, cap, src, n, level);
                double t = now() - t0;
                if (base_ZSTD_isError(z)) { fprintf(stderr, "compress error\n"); return 1; }
                if (cand) { sc = z; if (t < best[1]) best[1] = t; } else { sb = z; if (t < best[0]) best[0] = t; }
            }
            if (sb != sc || memcmp(zb, zc, sb)) { fprintf(stderr, "%s: compressed frames differ\n", argv[fi]); return 1; }
            for (int k = 0; k < 4; k++) {
                int cand = ((r & 1) ? (k == 0 || k == 3) : (k == 1 || k == 2));
                memset(out, 0, 64);
                double t0 = now();
                size_t d = cand ? cand_ZSTD_decompressDCtx(dc, out, n, zb, sb)
                                : base_ZSTD_decompressDCtx(db, out, n, zb, sb);
                double t = now() - t0;
                if (d != n || memcmp(out, src, n)) { fprintf(stderr, "%s: roundtrip failed\n", argv[fi]); return 1; }
                if (cand) { if (t < best[3]) best[3] = t; } else { if (t < best[2]) best[2] = t; }
            }
        }
        double gc = best[0] / best[1], gd = best[2] / best[3];
        logc += log(gc); logd += log(gd); nfiles++;
        const char* name = strrchr(argv[fi], '/'); name = name ? name + 1 : argv[fi];
        printf("%-10s %10zu %7.1fMB/s %7.1fMB/s %+7.2f%% | %7.0fMB/s %7.0fMB/s %+7.2f%%\n", name, n,
               n / best[0] / 1e6, n / best[1] / 1e6, 100 * (gc - 1), n / best[2] / 1e6, n / best[3] / 1e6, 100 * (gd - 1));
        free(src); free(zb); free(zc); free(out);
    }
    printf("GEOMEAN level %d, %d reps: compression %+.2f%%  decompression %+.2f%%\n", level, reps,
           100 * (exp(logc / nfiles) - 1), 100 * (exp(logd / nfiles) - 1));
    return 0;
}
