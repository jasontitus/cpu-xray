#include <math.h>
#include <sqlite3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EMB_DIM 1536
#define NUM_TOPICS 100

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

static void normalize_vec(float *v, int dim) {
    double sum = 0.0;
    for (int i = 0; i < dim; ++i) sum += (double)v[i] * (double)v[i];
    float inv = (sum > 0.0) ? (float)(1.0 / sqrt(sum)) : 1.0f;
    for (int i = 0; i < dim; ++i) v[i] *= inv;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: gen_db <db_path> [num_rows]\n");
        return 2;
    }
    const char *db_path = argv[1];
    int n_rows = (argc >= 3) ? atoi(argv[2]) : 40000;
    if (n_rows < 1000) n_rows = 1000;

    remove(db_path);
    sqlite3 *db = NULL;
    if (sqlite3_open(db_path, &db) != SQLITE_OK) {
        fprintf(stderr, "open failed: %s\n", sqlite3_errmsg(db));
        return 1;
    }

    const char *setup_sql =
        "PRAGMA page_size = 16384;"
        "PRAGMA journal_mode = OFF;"
        "PRAGMA synchronous = OFF;"
        "CREATE TABLE items ("
        "  id INTEGER PRIMARY KEY,"
        "  title TEXT NOT NULL UNIQUE,"
        "  topic TEXT NOT NULL,"
        "  embedding BLOB NOT NULL"
        ");";
    char *err = NULL;
    if (sqlite3_exec(db, setup_sql, NULL, NULL, &err) != SQLITE_OK) {
        fprintf(stderr, "setup failed: %s\n", err);
        sqlite3_free(err);
        return 1;
    }

    uint64_t rng = 0x20261210CAFEBABEULL;
    float *centroids = (float *)malloc((size_t)NUM_TOPICS * EMB_DIM * sizeof(float));
    float *vec = (float *)malloc(EMB_DIM * sizeof(float));
    if (!centroids || !vec) return 1;

    for (int t = 0; t < NUM_TOPICS; ++t) {
        float *c = centroids + (size_t)t * EMB_DIM;
        for (int d = 0; d < EMB_DIM; ++d) c[d] = rand_unit(&rng);
        normalize_vec(c, EMB_DIM);
    }

    if (sqlite3_exec(db, "BEGIN TRANSACTION;", NULL, NULL, &err) != SQLITE_OK) {
        fprintf(stderr, "begin failed: %s\n", err);
        return 1;
    }

    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(
            db, "INSERT INTO items(id, title, topic, embedding) VALUES (?1, ?2, ?3, ?4);",
            -1, &stmt, NULL) != SQLITE_OK) {
        fprintf(stderr, "prepare failed: %s\n", sqlite3_errmsg(db));
        return 1;
    }

    int topic_counts[NUM_TOPICS];
    memset(topic_counts, 0, sizeof(topic_counts));

    char title_buf[64];
    char topic_buf[32];
    for (int i = 1; i <= n_rows; ++i) {
        int topic = (i == 1) ? 7 : ((i == 2) ? 42 : (i % NUM_TOPICS));
        int rank_in_topic = topic_counts[topic]++;
        const float *c = centroids + (size_t)topic * EMB_DIM;
        /* Scale per-dim noise by 1/sqrt(EMB_DIM) so same-topic items land at
           realistic cosine similarities (~0.75..0.98) with strict ordering. */
        float base_noise = (rank_in_topic == 0)
                               ? 0.0f
                               : (0.18f + 0.035f * (float)(rank_in_topic < 40 ? rank_in_topic : 40));
        float noise_scale = base_noise / sqrtf((float)EMB_DIM / 3.0f);
        float mag_scale = 0.7f + 0.6f * ((float)(i % 13) / 12.0f);
        for (int d = 0; d < EMB_DIM; ++d) {
            vec[d] = (c[d] + noise_scale * rand_unit(&rng)) * mag_scale;
        }

        if (i == 1) {
            snprintf(title_buf, sizeof(title_buf), "x");
        } else if (i == 2) {
            snprintf(title_buf, sizeof(title_buf), "y");
        } else {
            snprintf(title_buf, sizeof(title_buf), "doc_%06d", i);
        }
        snprintf(topic_buf, sizeof(topic_buf), "topic_%02d", topic);

        sqlite3_reset(stmt);
        sqlite3_clear_bindings(stmt);
        sqlite3_bind_int(stmt, 1, i);
        sqlite3_bind_text(stmt, 2, title_buf, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, topic_buf, -1, SQLITE_TRANSIENT);
        sqlite3_bind_blob(stmt, 4, vec, EMB_DIM * (int)sizeof(float), SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) != SQLITE_DONE) {
            fprintf(stderr, "insert %d failed: %s\n", i, sqlite3_errmsg(db));
            return 1;
        }
    }

    sqlite3_finalize(stmt);
    if (sqlite3_exec(db, "COMMIT;", NULL, NULL, &err) != SQLITE_OK) {
        fprintf(stderr, "commit failed: %s\n", err);
        return 1;
    }

    free(vec);
    free(centroids);
    sqlite3_close(db);
    printf("generated %s (%d rows x %d-dim float32)\n", db_path, n_rows, EMB_DIM);
    return 0;
}
