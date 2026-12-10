CC ?= clang
UNAME_M := $(shell uname -m)
SIMD_FLAGS :=
ifeq ($(UNAME_M),x86_64)
SIMD_FLAGS := -mavx2 -mfma
endif
CFLAGS ?= -O3 -g -Wall -Wextra
LDFLAGS ?= -lsqlite3 -lm

all: gen_db sqlite_sim_base sqlite_sim_opt

gen_db: gen_db.c
	$(CC) -O3 -Wall -Wextra -o gen_db gen_db.c $(LDFLAGS)

sqlite_sim_base: vec_sim_base.c
	$(CC) $(CFLAGS) -o sqlite_sim_base vec_sim_base.c $(LDFLAGS)

sqlite_sim_opt: vec_sim_opt.c
	$(CC) $(CFLAGS) $(SIMD_FLAGS) -o sqlite_sim_opt vec_sim_opt.c $(LDFLAGS)

test: sqlite_sim_base sqlite_sim_opt
	CPU_XRAY_BASELINE_BIN=./sqlite_sim_base CPU_XRAY_CANDIDATE_BIN=./sqlite_sim_opt python3 test_edges.py

clean:
	rm -f gen_db sqlite_sim_base sqlite_sim_opt items.db
	rm -rf sqlite_sim_base.dSYM sqlite_sim_opt.dSYM
