# Reproduces the upstream asg017/sqlite-vec case study.
#
#   make setup      # clone sqlite-vec at the pinned baseline commit
#   make db         # generate the four vec0 benchmark databases
#   make test       # adversarial differential edge suite against dist/vec0
#   make bench      # build bench_vec0 from $(SQLITE_VEC_REPO)
#
# Point SQLITE_VEC_REPO at a checkout of a PR branch and rebuild with
# `make bench OUT=bench_pr377` to get a candidate binary for ABBA/parity runs.

SQLITE_VEC_REPO ?= $(CURDIR)/sqlite-vec
SQLITE_VEC_COMMIT ?= 04d28bd21773981e2d266bbf6aa4efbd011eb4f6
DB_DIR ?= $(CURDIR)/db
OUT ?= bench_vec0
CC ?= cc

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    SIMD_FLAGS = -mcpu=apple-m1 -DSQLITE_VEC_ENABLE_NEON
  else
    SIMD_FLAGS = -mavx -mavx2 -DSQLITE_VEC_ENABLE_AVX
  endif
else
  ifeq ($(UNAME_M),aarch64)
    SIMD_FLAGS = -DSQLITE_VEC_ENABLE_NEON
  else
    SIMD_FLAGS = -mavx -mavx2 -DSQLITE_VEC_ENABLE_AVX
  endif
endif

DBS = $(DB_DIR)/f32_cos.db $(DB_DIR)/f32_l2.db $(DB_DIR)/i8_cos.db $(DB_DIR)/i8_l2.db

.PHONY: setup db test bench clean

setup: $(SQLITE_VEC_REPO)/sqlite-vec.h

$(SQLITE_VEC_REPO)/sqlite-vec.h:
	@test -d $(SQLITE_VEC_REPO)/.git || \
	  git clone --depth 1 https://github.com/asg017/sqlite-vec.git $(SQLITE_VEC_REPO)
	cd $(SQLITE_VEC_REPO) && git fetch --depth 1 origin $(SQLITE_VEC_COMMIT) && git checkout $(SQLITE_VEC_COMMIT)
	cd $(SQLITE_VEC_REPO) && ./scripts/vendor.sh
	$(MAKE) -C $(SQLITE_VEC_REPO) sqlite-vec.h
	$(MAKE) -C $(SQLITE_VEC_REPO) loadable

$(OUT): bench_vec0.c $(SQLITE_VEC_REPO)/sqlite-vec.h
	$(CC) -O3 -g -Wall -Wextra $(SIMD_FLAGS) -DSQLITE_CORE -DSQLITE_VEC_STATIC \
	  -I$(SQLITE_VEC_REPO) -I$(SQLITE_VEC_REPO)/vendor \
	  bench_vec0.c $(SQLITE_VEC_REPO)/sqlite-vec.c -lsqlite3 -lm -o $@

bench: $(OUT)

$(DB_DIR):
	mkdir -p $(DB_DIR)

$(DB_DIR)/f32_cos.db: | $(DB_DIR) $(OUT)
	$(abspath $(OUT)) gen $@ float_cosine 50000 768
$(DB_DIR)/f32_l2.db: | $(DB_DIR) $(OUT)
	$(abspath $(OUT)) gen $@ float_l2 50000 768
$(DB_DIR)/i8_cos.db: | $(DB_DIR) $(OUT)
	$(abspath $(OUT)) gen $@ int8_cosine 100000 768
$(DB_DIR)/i8_l2.db: | $(DB_DIR) $(OUT)
	$(abspath $(OUT)) gen $@ int8_l2 100000 768

db: $(DBS)

test: $(OUT) $(DBS)
	SQLITE_VEC_REPO=$(SQLITE_VEC_REPO) SQLITE_VEC_BENCH_DB_DIR=$(DB_DIR) \
	  python3 test_svec_edges.py

clean:
	rm -f bench_vec0 bench_base bench_pr377 bench_pr378 bench_pr379
	rm -rf $(DB_DIR)
