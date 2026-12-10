#include <math.h>
#include <sqlite3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

typedef struct {
    int id;
    double sim;
} TopHit;

typedef struct {
    const char *title;
    int target_id;
    int n_floats;
    float *unit_vec;
    int valid;
    int count;
    TopHit hits[20];
} QuerySlot;

static inline int hit_better(double sim_a, int id_a, double sim_b, int id_b) {
    if (sim_a != sim_b) return sim_a > sim_b;
    return id_a < id_b;
}

static void insert_top_k(QuerySlot *qs, int top_k, int id, double sim) {
    if (qs->count == top_k && !hit_better(sim, id, qs->hits[top_k - 1].sim, qs->hits[top_k - 1].id)) {
        return;
    }
    int pos = (qs->count < top_k) ? qs->count++ : (top_k - 1);
    while (pos > 0 && hit_better(sim, id, qs->hits[pos - 1].sim, qs->hits[pos - 1].id)) {
        qs->hits[pos] = qs->hits[pos - 1];
        --pos;
    }
    qs->hits[pos].id = id;
    qs->hits[pos].sim = sim;
}

/*
 * Iteration 6: Single-pass L1D-hot fused NEON kernel.
 * Loads each 6 KiB row embedding ONCE from SQLite mmap/B-tree, computes ||a||^2
 * ONCE, and scores up to 4 unit-normalized query vectors simultaneously in
 * registers — cutting SQLite B-tree scans, _platform_memmove, and DRAM reads
 * by Qx while preserving exact float32 NEON cosine similarity.
 */
__attribute__((noinline))
static void score_row_batch4(
    const unsigned char *ab, int n_floats,
    const float *b0, const float *b1, const float *b2, const float *b3,
    double out_sims[4]
) {
    int i = 0;
    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0, na = 0.0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t na_a = vdupq_n_f32(0.0f), na_b = vdupq_n_f32(0.0f);
    float32x4_t s0_a = vdupq_n_f32(0.0f), s0_b = vdupq_n_f32(0.0f);
    float32x4_t s1_a = vdupq_n_f32(0.0f), s1_b = vdupq_n_f32(0.0f);
    float32x4_t s2_a = vdupq_n_f32(0.0f), s2_b = vdupq_n_f32(0.0f);
    float32x4_t s3_a = vdupq_n_f32(0.0f), s3_b = vdupq_n_f32(0.0f);
    for (; i + 8 <= n_floats; i += 8) {
        float af[8];
        memcpy(af, ab + (size_t)i * sizeof(float), sizeof(af));
        float32x4_t a_a = vld1q_f32(af + 0);
        float32x4_t a_b = vld1q_f32(af + 4);
        na_a = vfmaq_f32(na_a, a_a, a_a);
        na_b = vfmaq_f32(na_b, a_b, a_b);
        s0_a = vfmaq_f32(s0_a, a_a, vld1q_f32(b0 + i + 0));
        s0_b = vfmaq_f32(s0_b, a_b, vld1q_f32(b0 + i + 4));
        s1_a = vfmaq_f32(s1_a, a_a, vld1q_f32(b1 + i + 0));
        s1_b = vfmaq_f32(s1_b, a_b, vld1q_f32(b1 + i + 4));
        s2_a = vfmaq_f32(s2_a, a_a, vld1q_f32(b2 + i + 0));
        s2_b = vfmaq_f32(s2_b, a_b, vld1q_f32(b2 + i + 4));
        s3_a = vfmaq_f32(s3_a, a_a, vld1q_f32(b3 + i + 0));
        s3_b = vfmaq_f32(s3_b, a_b, vld1q_f32(b3 + i + 4));
    }
    na = (double)vaddvq_f32(vaddq_f32(na_a, na_b));
    d0 = (double)vaddvq_f32(vaddq_f32(s0_a, s0_b));
    d1 = (double)vaddvq_f32(vaddq_f32(s1_a, s1_b));
    d2 = (double)vaddvq_f32(vaddq_f32(s2_a, s2_b));
    d3 = (double)vaddvq_f32(vaddq_f32(s3_a, s3_b));
#elif defined(__AVX2__)
    __m256 vna = _mm256_setzero_ps();
    __m256 vs0 = _mm256_setzero_ps(), vs1 = _mm256_setzero_ps();
    __m256 vs2 = _mm256_setzero_ps(), vs3 = _mm256_setzero_ps();
    for (; i + 8 <= n_floats; i += 8) {
        float af[8];
        memcpy(af, ab + (size_t)i * sizeof(float), sizeof(af));
        __m256 va = _mm256_loadu_ps(af);
        vna = _mm256_fmadd_ps(va, va, vna);
        vs0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0 + i), vs0);
        vs1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1 + i), vs1);
        vs2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2 + i), vs2);
        vs3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3 + i), vs3);
    }
    float tna[8], t0[8], t1[8], t2[8], t3[8];
    _mm256_storeu_ps(tna, vna); _mm256_storeu_ps(t0, vs0);
    _mm256_storeu_ps(t1, vs1);  _mm256_storeu_ps(t2, vs2);
    _mm256_storeu_ps(t3, vs3);
    for (int lane = 0; lane < 8; ++lane) {
        na += (double)tna[lane];
        d0 += (double)t0[lane]; d1 += (double)t1[lane];
        d2 += (double)t2[lane]; d3 += (double)t3[lane];
    }
#endif
    for (; i < n_floats; ++i) {
        float a = 0.0f;
        memcpy(&a, ab + (size_t)i * sizeof(float), sizeof(float));
        double da = (double)a;
        na += da * da;
        d0 += da * (double)b0[i];
        d1 += da * (double)b1[i];
        d2 += da * (double)b2[i];
        d3 += da * (double)b3[i];
    }
    double norm_a = (na > 0.0) ? sqrt(na) : 0.0;
    double raw[4] = {d0, d1, d2, d3};
    for (int k = 0; k < 4; ++k) {
        double s = (norm_a > 0.0) ? (raw[k] / norm_a) : 0.0;
        out_sims[k] = (s == 0.0) ? 0.0 : s;
    }
}

__attribute__((noinline))
static double score_row_single(const unsigned char *ab, const float *b_unit, int n_floats, double *cached_inv_na) {
    int i = 0;
    double dot = 0.0;
    double na = 0.0;
    int need_na = (*cached_inv_na < 0.0);
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
    float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
    if (need_na) {
        float32x4_t na0 = vdupq_n_f32(0.0f), na1 = vdupq_n_f32(0.0f);
        float32x4_t na2 = vdupq_n_f32(0.0f), na3 = vdupq_n_f32(0.0f);
        for (; i + 16 <= n_floats; i += 16) {
            float af[16];
            memcpy(af, ab + (size_t)i * sizeof(float), sizeof(af));
            float32x4_t a0 = vld1q_f32(af + 0), a1 = vld1q_f32(af + 4);
            float32x4_t a2 = vld1q_f32(af + 8), a3 = vld1q_f32(af + 12);
            d0 = vfmaq_f32(d0, a0, vld1q_f32(b_unit + i + 0));
            na0 = vfmaq_f32(na0, a0, a0);
            d1 = vfmaq_f32(d1, a1, vld1q_f32(b_unit + i + 4));
            na1 = vfmaq_f32(na1, a1, a1);
            d2 = vfmaq_f32(d2, a2, vld1q_f32(b_unit + i + 8));
            na2 = vfmaq_f32(na2, a2, a2);
            d3 = vfmaq_f32(d3, a3, vld1q_f32(b_unit + i + 12));
            na3 = vfmaq_f32(na3, a3, a3);
        }
        na = (double)vaddvq_f32(vaddq_f32(vaddq_f32(na0, na1), vaddq_f32(na2, na3)));
    } else {
        for (; i + 16 <= n_floats; i += 16) {
            float af[16];
            memcpy(af, ab + (size_t)i * sizeof(float), sizeof(af));
            d0 = vfmaq_f32(d0, vld1q_f32(af + 0), vld1q_f32(b_unit + i + 0));
            d1 = vfmaq_f32(d1, vld1q_f32(af + 4), vld1q_f32(b_unit + i + 4));
            d2 = vfmaq_f32(d2, vld1q_f32(af + 8), vld1q_f32(b_unit + i + 8));
            d3 = vfmaq_f32(d3, vld1q_f32(af + 12), vld1q_f32(b_unit + i + 12));
        }
    }
    dot = (double)vaddvq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
#elif defined(__AVX2__)
    __m256 vd0 = _mm256_setzero_ps(), vd1 = _mm256_setzero_ps();
    if (need_na) {
        __m256 vna0 = _mm256_setzero_ps(), vna1 = _mm256_setzero_ps();
        for (; i + 16 <= n_floats; i += 16) {
            float af[16];
            memcpy(af, ab + (size_t)i * sizeof(float), sizeof(af));
            __m256 a0 = _mm256_loadu_ps(af + 0), a1 = _mm256_loadu_ps(af + 8);
            vd0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(b_unit + i + 0), vd0);
            vna0 = _mm256_fmadd_ps(a0, a0, vna0);
            vd1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(b_unit + i + 8), vd1);
            vna1 = _mm256_fmadd_ps(a1, a1, vna1);
        }
        float tna[8];
        _mm256_storeu_ps(tna, _mm256_add_ps(vna0, vna1));
        for (int lane = 0; lane < 8; ++lane) na += (double)tna[lane];
    } else {
        for (; i + 16 <= n_floats; i += 16) {
            float af[16];
            memcpy(af, ab + (size_t)i * sizeof(float), sizeof(af));
            vd0 = _mm256_fmadd_ps(_mm256_loadu_ps(af + 0), _mm256_loadu_ps(b_unit + i + 0), vd0);
            vd1 = _mm256_fmadd_ps(_mm256_loadu_ps(af + 8), _mm256_loadu_ps(b_unit + i + 8), vd1);
        }
    }
    float td[8];
    _mm256_storeu_ps(td, _mm256_add_ps(vd0, vd1));
    for (int lane = 0; lane < 8; ++lane) dot += (double)td[lane];
#endif
    for (; i < n_floats; ++i) {
        float a = 0.0f;
        memcpy(&a, ab + (size_t)i * sizeof(float), sizeof(float));
        dot += (double)a * (double)b_unit[i];
        if (need_na) na += (double)a * (double)a;
    }
    if (need_na) {
        *cached_inv_na = (na > 0.0) ? sqrt(na) : 0.0;
    }
    double norm_a = *cached_inv_na;
    double s = (norm_a > 0.0) ? (dot / norm_a) : 0.0;
    return (s == 0.0) ? 0.0 : s;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: sqlite_sim <db_path> <item_title> [more_titles...]\n");
        return 2;
    }
    const char *db_path = argv[1];
    const int top_k = 20;
    int n_queries = argc - 2;

    sqlite3 *db = NULL;
    if (sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK) {
        fprintf(stderr, "sqlite3_open_v2 failed: %s\n", sqlite3_errmsg(db));
        return 1;
    }
    sqlite3_exec(db, "PRAGMA mmap_size = 536870912; PRAGMA cache_size = -4000;", NULL, NULL, NULL);

    QuerySlot *queries = (QuerySlot *)calloc((size_t)n_queries, sizeof(QuerySlot));
    if (!queries) {
        sqlite3_close(db);
        return 1;
    }

    sqlite3_stmt *q_stmt = NULL;
    sqlite3_stmt *scan_stmt = NULL;
    sqlite3_stmt *meta_stmt = NULL;
    if (sqlite3_prepare_v2(db, "SELECT id, embedding FROM items WHERE title = ?1;", -1, &q_stmt, NULL) != SQLITE_OK ||
        sqlite3_prepare_v2(db, "SELECT id, embedding FROM items;", -1, &scan_stmt, NULL) != SQLITE_OK ||
        sqlite3_prepare_v2(db, "SELECT title, topic FROM items WHERE id = ?1;", -1, &meta_stmt, NULL) != SQLITE_OK) {
        fprintf(stderr, "prepare failed: %s\n", sqlite3_errmsg(db));
        free(queries);
        sqlite3_finalize(q_stmt);
        sqlite3_finalize(scan_stmt);
        sqlite3_finalize(meta_stmt);
        sqlite3_close(db);
        return 1;
    }

    int expected_floats = 0;
    int valid_count = 0;
    for (int q = 0; q < n_queries; ++q) {
        queries[q].title = argv[q + 2];
        sqlite3_reset(q_stmt);
        sqlite3_clear_bindings(q_stmt);
        sqlite3_bind_text(q_stmt, 1, queries[q].title, -1, SQLITE_STATIC);
        if (sqlite3_step(q_stmt) != SQLITE_ROW) continue;
        int tid = sqlite3_column_int(q_stmt, 0);
        int bytes_b = sqlite3_column_bytes(q_stmt, 1);
        const unsigned char *bb = (const unsigned char *)sqlite3_column_blob(q_stmt, 1);
        if (!bb || bytes_b <= 0 || (bytes_b % (int)sizeof(float)) != 0) continue;
        int nf = bytes_b / (int)sizeof(float);
        float *uvec = (float *)malloc((size_t)nf * sizeof(float));
        if (!uvec) return 1;
        double nb = 0.0;
        for (int i = 0; i < nf; ++i) {
            float v = 0.0f;
            memcpy(&v, bb + (size_t)i * sizeof(float), sizeof(float));
            uvec[i] = v;
            nb += (double)v * (double)v;
        }
        float inv = (nb > 0.0) ? (float)(1.0 / sqrt(nb)) : 0.0f;
        for (int i = 0; i < nf; ++i) uvec[i] *= inv;
        queries[q].target_id = tid;
        queries[q].n_floats = nf;
        queries[q].unit_vec = uvec;
        queries[q].valid = 1;
        if (expected_floats == 0) expected_floats = nf;
        ++valid_count;
    }

    /* Single pass over SQLite table, scoring all active queries per row while embedding is L1D-hot. */
    if (valid_count > 0) {
        int rc;
        while ((rc = sqlite3_step(scan_stmt)) == SQLITE_ROW) {
            int row_id = sqlite3_column_int(scan_stmt, 0);
            int bytes_a = sqlite3_column_bytes(scan_stmt, 1);
            const unsigned char *ab = (const unsigned char *)sqlite3_column_blob(scan_stmt, 1);
            if (!ab || bytes_a <= 0 || (bytes_a % (int)sizeof(float)) != 0) continue;
            int nf = bytes_a / (int)sizeof(float);

            int q = 0;
            double cached_inv_na = -1.0;
            while (q + 4 <= n_queries) {
                if (queries[q].valid && queries[q + 1].valid && queries[q + 2].valid && queries[q + 3].valid &&
                    queries[q].n_floats == nf && queries[q + 1].n_floats == nf &&
                    queries[q + 2].n_floats == nf && queries[q + 3].n_floats == nf) {
                    double sims[4];
                    score_row_batch4(
                        ab, nf,
                        queries[q].unit_vec, queries[q + 1].unit_vec,
                        queries[q + 2].unit_vec, queries[q + 3].unit_vec,
                        sims
                    );
                    for (int k = 0; k < 4; ++k) {
                        if (row_id != queries[q + k].target_id) {
                            insert_top_k(&queries[q + k], top_k, row_id, sims[k]);
                        }
                    }
                    q += 4;
                    continue;
                }
                break;
            }
            for (; q < n_queries; ++q) {
                if (!queries[q].valid || queries[q].n_floats != nf || row_id == queries[q].target_id) {
                    continue;
                }
                double sim = score_row_single(ab, queries[q].unit_vec, nf, &cached_inv_na);
                insert_top_k(&queries[q], top_k, row_id, sim);
            }
        }
        if (rc != SQLITE_DONE) {
            fprintf(stderr, "scan step failed: %s\n", sqlite3_errmsg(db));
            return 1;
        }
    }

    sqlite3_stmt *null_stmt = NULL;
    sqlite3_prepare_v2(
        db, "SELECT id, title, topic FROM items WHERE title != ?1 ORDER BY id ASC LIMIT ?2;",
        -1, &null_stmt, NULL
    );
    for (int q = 0; q < n_queries; ++q) {
        if (!queries[q].valid) {
            if (null_stmt) {
                sqlite3_reset(null_stmt);
                sqlite3_clear_bindings(null_stmt);
                sqlite3_bind_text(null_stmt, 1, queries[q].title, -1, SQLITE_STATIC);
                sqlite3_bind_int(null_stmt, 2, top_k);
                while (sqlite3_step(null_stmt) == SQLITE_ROW) {
                    int id = sqlite3_column_int(null_stmt, 0);
                    const unsigned char *title = sqlite3_column_text(null_stmt, 1);
                    const unsigned char *topic = sqlite3_column_text(null_stmt, 2);
                    printf("%s\t%d\t%s\t%s\t0.000\n", queries[q].title, id,
                           title ? (const char *)title : "",
                           topic ? (const char *)topic : "");
                }
            }
            continue;
        }
        for (int h = 0; h < queries[q].count; ++h) {
            int id = queries[q].hits[h].id;
            double sim = queries[q].hits[h].sim;
            if (sim == 0.0) sim = 0.0;
            sqlite3_reset(meta_stmt);
            sqlite3_bind_int(meta_stmt, 1, id);
            const unsigned char *title = NULL;
            const unsigned char *topic = NULL;
            if (sqlite3_step(meta_stmt) == SQLITE_ROW) {
                title = sqlite3_column_text(meta_stmt, 0);
                topic = sqlite3_column_text(meta_stmt, 1);
            }
            printf("%s\t%d\t%s\t%s\t%.3f\n", queries[q].title, id,
                   title ? (const char *)title : "",
                   topic ? (const char *)topic : "", sim);
        }
        free(queries[q].unit_vec);
    }
    sqlite3_finalize(null_stmt);

    free(queries);
    sqlite3_finalize(q_stmt);
    sqlite3_finalize(scan_stmt);
    sqlite3_finalize(meta_stmt);
    sqlite3_close(db);
    return 0;
}
