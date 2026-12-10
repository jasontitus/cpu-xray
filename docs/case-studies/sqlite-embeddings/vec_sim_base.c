#include <math.h>
#include <sqlite3.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Baseline SQLite custom scalar UDF: cosine similarity between two packed
 * float32 embedding BLOBs. Uses straightforward scalar C without SIMD or
 * sqlite3_get_auxdata() caching.
 */
__attribute__((noinline))
static double cosine_sim_f32(const unsigned char *ab, const unsigned char *bb, int n_floats) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (int i = 0; i < n_floats; ++i) {
        float a = 0.0f;
        float b = 0.0f;
        memcpy(&a, ab + (size_t)i * sizeof(float), sizeof(float));
        memcpy(&b, bb + (size_t)i * sizeof(float), sizeof(float));
        dot += (double)a * (double)b;
        na += (double)a * (double)a;
        nb += (double)b * (double)b;
    }
    double denom = sqrt(na) * sqrt(nb);
    if (denom <= 0.0) {
        return 0.0;
    }
    return dot / denom;
}

static void vec_cosine_sim_udf(sqlite3_context *ctx, int argc, sqlite3_value **argv) {
    if (argc != 2) {
        sqlite3_result_error(ctx, "vec_cosine_sim expects 2 blob arguments", -1);
        return;
    }
    if (sqlite3_value_type(argv[0]) != SQLITE_BLOB || sqlite3_value_type(argv[1]) != SQLITE_BLOB) {
        sqlite3_result_null(ctx);
        return;
    }
    int bytes_a = sqlite3_value_bytes(argv[0]);
    int bytes_b = sqlite3_value_bytes(argv[1]);
    if (bytes_a != bytes_b || bytes_a <= 0 || (bytes_a % (int)sizeof(float)) != 0) {
        sqlite3_result_error(ctx, "embedding blobs must have equal nonzero float32 length", -1);
        return;
    }
    const unsigned char *ab = (const unsigned char *)sqlite3_value_blob(argv[0]);
    const unsigned char *bb = (const unsigned char *)sqlite3_value_blob(argv[1]);
    double score = cosine_sim_f32(ab, bb, bytes_a / (int)sizeof(float));
    sqlite3_result_double(ctx, score);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: sqlite_sim <db_path> <item_title> [more_titles...]\n");
        return 2;
    }
    const char *db_path = argv[1];
    int top_k = 20;

    sqlite3 *db = NULL;
    if (sqlite3_open_v2(db_path, &db, SQLITE_OPEN_READONLY, NULL) != SQLITE_OK) {
        fprintf(stderr, "sqlite3_open_v2 failed: %s\n", sqlite3_errmsg(db));
        return 1;
    }

    /* Keep DB pages cached in SQLite's page cache so the workload is CPU-bound. */
    sqlite3_exec(db, "PRAGMA cache_size = -350000;", NULL, NULL, NULL);

    if (sqlite3_create_function_v2(
            db, "vec_cosine_sim", 2, SQLITE_UTF8 | SQLITE_DETERMINISTIC,
            NULL, vec_cosine_sim_udf, NULL, NULL, NULL) != SQLITE_OK) {
        fprintf(stderr, "create_function failed: %s\n", sqlite3_errmsg(db));
        sqlite3_close(db);
        return 1;
    }

    const char *sql =
        "SELECT id, title, topic, "
        "       vec_cosine_sim(embedding, (SELECT embedding FROM items WHERE title = ?1)) AS sim "
        "FROM items "
        "WHERE title != ?1 "
        "ORDER BY sim DESC, id ASC "
        "LIMIT ?2;";

    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != SQLITE_OK) {
        fprintf(stderr, "prepare failed: %s\n", sqlite3_errmsg(db));
        sqlite3_close(db);
        return 1;
    }

    for (int q = 2; q < argc; ++q) {
        const char *target_title = argv[q];
        sqlite3_reset(stmt);
        sqlite3_clear_bindings(stmt);
        sqlite3_bind_text(stmt, 1, target_title, -1, SQLITE_STATIC);
        sqlite3_bind_int(stmt, 2, top_k);

        int rc;
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            int id = sqlite3_column_int(stmt, 0);
            const unsigned char *title = sqlite3_column_text(stmt, 1);
            const unsigned char *topic = sqlite3_column_text(stmt, 2);
            double sim = sqlite3_column_double(stmt, 3);
            printf("%s\t%d\t%s\t%s\t%.3f\n", target_title, id,
                   title ? (const char *)title : "",
                   topic ? (const char *)topic : "", sim);
        }
        if (rc != SQLITE_DONE) {
            fprintf(stderr, "step failed: %s\n", sqlite3_errmsg(db));
            sqlite3_finalize(stmt);
            sqlite3_close(db);
            return 1;
        }
    }

    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return 0;
}
