/*
 * bench_vec0.c - end-to-end `vec0` KNN harness for asg017/sqlite-vec.
 *
 * Generates deterministic databases and runs the full virtual-table path
 * (`WHERE embedding MATCH ? AND k = ? ORDER BY distance`), so measured time
 * includes blob reads, chunk iteration, distance kernels, and top-k selection.
 * Output is `q<query>\t<rowid>\t<distance %.4f>`, which makes byte-identical
 * stdout across two binaries exact parity evidence for the same database.
 *
 * Build (static, in-tree):
 *   cc -O3 -g -DSQLITE_CORE -DSQLITE_VEC_STATIC -I<sqlite-vec> -I<sqlite-vec>/vendor \
 *      bench_vec0.c <sqlite-vec>/sqlite-vec.c -lsqlite3 -lm -o bench_vec0
 * Add the target's SIMD flags (`-mcpu=apple-m1 -DSQLITE_VEC_ENABLE_NEON` on Apple
 * Silicon, `-mavx -mavx2 -DSQLITE_VEC_ENABLE_AVX` on x86-64).
 *
 *   ./bench_vec0 gen   i8_cos.db int8_cosine 100000 768
 *   ./bench_vec0 query i8_cos.db int8_cosine 768 20 30
 */
#include <math.h>
#include <sqlite3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sqlite-vec.h"

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_unit(uint64_t *state) {
    uint32_t u = (uint32_t)(splitmix64(state) >> 40);
    return ((float)u / (float)(1u << 24)) * 2.0f - 1.0f;
}

static int generate_db(const char *db_path, const char *mode, int n_rows, int dim) {
    remove(db_path);
    sqlite3 *db = NULL;
    if (sqlite3_open(db_path, &db) != SQLITE_OK) return 1;
    sqlite3_vec_init(db, NULL, NULL);
    sqlite3_exec(db, "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;", NULL, NULL, NULL);

    char ddl[512];
    int is_int8 = (strncmp(mode, "int8_", 5) == 0);
    const char *metric = strstr(mode, "cosine") ? "cosine" : (strstr(mode, "l1") ? "l1" : "l2");
    snprintf(ddl, sizeof(ddl),
             "CREATE VIRTUAL TABLE vec_items USING vec0(embedding %s[%d] distance_metric=%s);",
             is_int8 ? "int8" : "float", dim, metric);
    char *err = NULL;
    if (sqlite3_exec(db, ddl, NULL, NULL, &err) != SQLITE_OK) {
        fprintf(stderr, "ddl failed: %s\n", err);
        sqlite3_free(err);
        return 1;
    }

    sqlite3_exec(db, "BEGIN;", NULL, NULL, NULL);
    sqlite3_stmt *ins = NULL;
    const char *sql = is_int8
        ? "INSERT INTO vec_items(rowid, embedding) VALUES (?1, vec_int8(?2));"
        : "INSERT INTO vec_items(rowid, embedding) VALUES (?1, ?2);";
    if (sqlite3_prepare_v2(db, sql, -1, &ins, NULL) != SQLITE_OK) {
        fprintf(stderr, "prepare ins failed: %s\n", sqlite3_errmsg(db));
        return 1;
    }

    uint64_t rng = 0x517E2026CAFEBABEULL;
    float *fbuf = (float *)malloc((size_t)dim * sizeof(float));
    int8_t *ibuf = (int8_t *)malloc((size_t)dim);
    for (int i = 1; i <= n_rows; ++i) {
        sqlite3_reset(ins);
        sqlite3_bind_int64(ins, 1, i);
        if (is_int8) {
            for (int d = 0; d < dim; ++d) {
                ibuf[d] = (int8_t)((int)(splitmix64(&rng) % 251) - 125);
            }
            sqlite3_bind_blob(ins, 2, ibuf, dim, SQLITE_STATIC);
        } else {
            for (int d = 0; d < dim; ++d) {
                fbuf[d] = rand_unit(&rng);
            }
            sqlite3_bind_blob(ins, 2, fbuf, dim * (int)sizeof(float), SQLITE_STATIC);
        }
        if (sqlite3_step(ins) != SQLITE_DONE) {
            fprintf(stderr, "insert %d failed: %s\n", i, sqlite3_errmsg(db));
            return 1;
        }
    }
    sqlite3_finalize(ins);
    sqlite3_exec(db, "COMMIT;", NULL, NULL, NULL);
    free(fbuf);
    free(ibuf);
    sqlite3_close(db);
    printf("generated %s (%s, %d rows x %d dims)\n", db_path, mode, n_rows, dim);
    return 0;
}

static int run_queries(const char *db_path, const char *mode, int dim, int k, int n_queries) {
    sqlite3 *db = NULL;
    if (sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK) return 1;
    sqlite3_vec_init(db, NULL, NULL);
    sqlite3_exec(db, "PRAGMA mmap_size = 536870912; PRAGMA cache_size = -64000;", NULL, NULL, NULL);
    int is_int8 = (strncmp(mode, "int8_", 5) == 0);
    const char *sql = is_int8
        ? "SELECT rowid, distance FROM vec_items WHERE embedding MATCH vec_int8(?1) AND k = ?2 ORDER BY distance;"
        : "SELECT rowid, distance FROM vec_items WHERE embedding MATCH ?1 AND k = ?2 ORDER BY distance;";
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != SQLITE_OK) {
        fprintf(stderr, "prepare query failed: %s\n", sqlite3_errmsg(db));
        return 1;
    }

    uint64_t rng = 0x9988776655443322ULL;
    float *fbuf = (float *)malloc((size_t)dim * sizeof(float));
    int8_t *ibuf = (int8_t *)malloc((size_t)dim);

    for (int q = 0; q < n_queries; ++q) {
        sqlite3_reset(stmt);
        sqlite3_clear_bindings(stmt);
        if (is_int8) {
            for (int d = 0; d < dim; ++d) ibuf[d] = (int8_t)((int)(splitmix64(&rng) % 251) - 125);
            sqlite3_bind_blob(stmt, 1, ibuf, dim, SQLITE_STATIC);
        } else {
            for (int d = 0; d < dim; ++d) fbuf[d] = rand_unit(&rng);
            sqlite3_bind_blob(stmt, 1, fbuf, dim * (int)sizeof(float), SQLITE_STATIC);
        }
        sqlite3_bind_int(stmt, 2, k);
        int rc;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            printf("q%d\t%lld\t%.4f\n", q, (long long)sqlite3_column_int64(stmt, 0),
                   sqlite3_column_double(stmt, 1));
        }
        if (rc != SQLITE_DONE) {
            fprintf(stderr, "query step failed: %s\n", sqlite3_errmsg(db));
            return 1;
        }
    }
    free(fbuf);
    free(ibuf);
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: bench_vec0 gen <db> <mode> <rows> <dim>\n"
                        "       bench_vec0 query <db> <mode> <dim> <k> <n_queries>\n");
        return 2;
    }
    if (strcmp(argv[1], "gen") == 0) {
        return generate_db(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    }
    if (strcmp(argv[1], "query") == 0) {
        return run_queries(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]));
    }
    return 2;
}
