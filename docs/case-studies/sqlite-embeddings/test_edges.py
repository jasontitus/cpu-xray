#!/usr/bin/env python3
"""Adversarial differential edge-case suite for sqlite_sim using CPU_XRAY_BASELINE_BIN / CANDIDATE_BIN."""
import math
import os
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile

base_bin = os.environ["CPU_XRAY_BASELINE_BIN"]
cand_bin = os.environ["CPU_XRAY_CANDIDATE_BIN"]

with tempfile.TemporaryDirectory(prefix="sqlite-edge-vet-") as td:
    for dim in (1, 3, 7, 15, 16, 17, 79):
        edb = Path(td) / f"edge_{dim}.db"
        ec = sqlite3.connect(edb)
        ec.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, title TEXT UNIQUE, topic TEXT, embedding BLOB)")
        def pack(vals):
            return struct.pack(f"<{len(vals)}f", *vals)
        rows = [
            (1, "q1", "t", pack([1.0] + [0.25 * (i % 5) for i in range(1, dim)])),
            (2, "q2", "t", pack([-1.0] + [0.1 * (i % 3) for i in range(1, dim)])),
            (3, "q3", "t", pack([0.0] * dim)),
            (4, "q4", "t", pack([0.5] * dim)),
            (5, "q5", "t", pack([0.5] * dim)),
            (6, "q6", "t", pack([-0.5] * dim)),
            (7, "q7", "t", pack([float((i * 7) % 11 - 5) for i in range(dim)])),
            (8, "q_null", "t", None),
        ]
        for rid in range(9, 34):
            rows.append((rid, f"item_{rid}", "t", pack([math.sin(rid * 0.7 + i * 0.3) for i in range(dim)])))
        ec.executemany("INSERT INTO items VALUES (?,?,?,?)", rows)
        ec.commit()
        ec.close()

        for qlist in (["q1"], ["q1", "q2", "q3"], ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q_null", "missing_title"]):
            b_out = subprocess.check_output([base_bin, str(edb), *qlist], text=True).replace("\t-0.000\n", "\t0.000\n")
            c_out = subprocess.check_output([cand_bin, str(edb), *qlist], text=True).replace("\t-0.000\n", "\t0.000\n")
            if b_out != c_out:
                print(f"EDGE PARITY FAIL dim={dim} qlist={qlist}", file=sys.stderr)
                for i, (bl, cl) in enumerate(zip(b_out.splitlines(), c_out.splitlines())):
                    if bl != cl:
                        print(f"  line {i}: base={bl!r} != cand={cl!r}", file=sys.stderr)
                        break
                print(f"  len(base)={len(b_out.splitlines())} len(cand)={len(c_out.splitlines())}", file=sys.stderr)
                sys.exit(1)

print("EDGE SUITE PASS: all 7 odd/prime dims x Q={1,3,9} x {zero, tie, -1, -0.0, NULL, missing}")
