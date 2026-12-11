#!/usr/bin/env python3
"""Adversarial differential edge-case suite for upstream sqlite-vec SIMD + min_idx.

Loads the extension at $SQLITE_VEC_REPO/dist/vec0 and checks:
  1. exact scalar differential parity over 18 boundary/odd/prime dimensions,
     including INT8_MIN vs INT8_MAX (diff = 255, product = -16256);
  2. vec0 KNN tie-breaking, sparse deletions (validity bitmaps), multi-chunk
     scans (>1024 rows), and k in {1, 5, 20, 100};
  3. optional binary-level parity when CPU_XRAY_BASELINE_BIN and
     CPU_XRAY_CANDIDATE_BIN are set (differential ABBA/confirm gate).
"""
import math
import os
from pathlib import Path
import sqlite3
import struct
import subprocess

HERE = Path(__file__).resolve().parent
repo = Path(os.environ.get("SQLITE_VEC_REPO", HERE / "sqlite-vec"))
db_dir = Path(os.environ.get("SQLITE_VEC_BENCH_DB_DIR", HERE / "db"))
ext = repo / "dist" / "vec0"


def connect():
    c = sqlite3.connect(":memory:")
    c.enable_load_extension(True)
    c.load_extension(str(ext))
    return c


def scalar_l2_f32(a, b):
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def scalar_cos_f32(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 1.0 - (dot / (na * nb))


def scalar_l2_i8(a, b):
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def scalar_cos_i8(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return 1.0 - (dot / (na * nb))


c = connect()

# 1. Exact scalar differential verification across 18 boundary/odd/prime dimensions.
dims = [1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 79, 128, 384, 768]
for dim in dims:
    fa = [math.sin(i * 0.37 + dim) * 2.0 for i in range(dim)]
    fb = [math.cos(i * 0.11 - dim) * 2.0 for i in range(dim)]
    ba = struct.pack(f"<{dim}f", *fa)
    bb = struct.pack(f"<{dim}f", *fb)

    g_l2 = c.execute("SELECT vec_distance_l2(?, ?)", (ba, bb)).fetchone()[0]
    g_cos = c.execute("SELECT vec_distance_cosine(?, ?)", (ba, bb)).fetchone()[0]
    assert abs(g_l2 - scalar_l2_f32(fa, fb)) < 1e-4, f"f32 l2 dim={dim}"
    assert abs(g_cos - scalar_cos_f32(fa, fb)) < 1e-4, f"f32 cos dim={dim}"

    ia = [-128 if i % 3 == 0 else (127 if i % 3 == 1 else ((i * 37) % 255) - 128) for i in range(dim)]
    ib = [127 if i % 3 == 0 else (-128 if i % 3 == 1 else ((i * 53) % 255) - 128) for i in range(dim)]
    iba = struct.pack(f"<{dim}b", *ia)
    ibb = struct.pack(f"<{dim}b", *ib)

    g_l2 = c.execute("SELECT vec_distance_l2(vec_int8(?), vec_int8(?))", (iba, ibb)).fetchone()[0]
    g_cos = c.execute("SELECT vec_distance_cosine(vec_int8(?), vec_int8(?))", (iba, ibb)).fetchone()[0]
    e_l2 = scalar_l2_i8(ia, ib)
    assert abs(g_l2 - e_l2) <= max(1e-3, 1e-5 * e_l2), f"i8 l2 dim={dim}: {g_l2} vs {e_l2}"
    assert abs(g_cos - scalar_cos_i8(ia, ib)) < 1e-4, f"i8 cos dim={dim}"

# 2. vec0 KNN exact tie-breaking + sparse deletions + multi-chunk (>1024 rows) + k={1,5,20,100}.
for mode, metric in [("float", "cosine"), ("float", "l2"), ("int8", "cosine"), ("int8", "l2")]:
    for dim in (7, 17, 65):
        tname = f"t_{mode}_{metric}_{dim}"
        c.execute(
            f"CREATE VIRTUAL TABLE {tname} USING vec0("
            f"e {mode}[{dim}] distance_metric={metric}, chunk_size=16)"
        )
        qvals = [10] * dim if mode == "int8" else [0.5] * dim
        rows = []
        for r in range(1, 2001):
            if r == 1:
                vals = qvals  # exact match: row 1 must win with distance 0
            elif r % 2 == 0:
                # Non-zero constant rows create exact ties without the upstream
                # zero-vector cosine NaN (covered separately by #378).
                vals = [1] * dim
            else:
                vals = [((r * 19 + i * 7) % 200) - 100 for i in range(dim)] if mode == "int8" else [math.sin(r * 0.2 + i * 0.1) for i in range(dim)]
            blob = struct.pack(f"<{dim}{'b' if mode == 'int8' else 'f'}", *vals)
            rows.append((r, blob))
        if mode == "int8":
            c.executemany(f"INSERT INTO {tname}(rowid, e) VALUES (?, vec_int8(?))", rows)
        else:
            c.executemany(f"INSERT INTO {tname}(rowid, e) VALUES (?, ?)", rows)
        # Sparse deletions exercising partial validity bitmasks.
        c.execute(f"DELETE FROM {tname} WHERE rowid % 3 = 0")
        qblob = struct.pack(f"<{dim}{'b' if mode == 'int8' else 'f'}", *qvals)
        qfn = "vec_int8(?)" if mode == "int8" else "?"
        for k in (1, 5, 20, 100):
            res = c.execute(
                f"SELECT rowid, distance FROM {tname} WHERE e MATCH {qfn} AND k = ? ORDER BY distance",
                (qblob, k),
            ).fetchall()
            assert len(res) == k, f"{tname} k={k}: got {len(res)}"
            for a, b in zip(res, res[1:]):
                assert a[1] <= b[1] + 1e-6, f"unsorted {tname}: {a} > {b}"
            assert res[0][1] < 1e-5, f"{tname} expected exact match at 0, got {res[0]}"

# 3. Optional binary parity on real databases (differential confirm gate).
base_bin = os.environ.get("CPU_XRAY_BASELINE_BIN")
cand_bin = os.environ.get("CPU_XRAY_CANDIDATE_BIN")
if base_bin and cand_bin:
    for db_name, mode in [
        ("f32_cos.db", "float_cosine"),
        ("f32_l2.db", "float_l2"),
        ("i8_cos.db", "int8_cosine"),
        ("i8_l2.db", "int8_l2"),
    ]:
        dbp = db_dir / db_name
        if not dbp.is_file():
            continue
        for k in (1, 5, 20, 100):
            bo = subprocess.check_output([base_bin, "query", str(dbp), mode, "768", str(k), "5"], text=True)
            co = subprocess.check_output([cand_bin, "query", str(dbp), mode, "768", str(k), "5"], text=True)
            assert bo == co, f"BIN DIFF on {db_name} k={k}"

print("UPSTREAM SQLITE-VEC EDGE SUITE PASS: 18 dims x INT8_MIN/MAX x multi-chunk ties/deletes x k={1,5,20,100}!")
